"""GenMask DiT: Wan-2.1 DiT adapted for segmentation mask generation.

VAE latent is concatenated in the temporal dimension with the noisy
mask latent. The clean input-image VAE frame is placed first with
timestep=0, and the noisy mask frame is placed second with the actual
mask timestep. This keeps the raw VAE representation at zero timestep
while predicting only the mask frame.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from safetensors.torch import load_file
from diffusers import WanTransformer3DModel
from diffusers.loaders.single_file_utils import convert_wan_transformer_to_diffusers


class GenMaskDiT(nn.Module):
    """DiT for direct mask generation via Flow Matching.

    Architecture: pure Wan-2.1 T2V DiT (in_channels=16, out_channels=16).
    VAE latent is temporally concatenated before noisy mask latent,
    leveraging Wan's built-in video processing with per-token timesteps.
    """

    def __init__(self, config):
        super().__init__()
        self.cfg = config

        self.transformer = WanTransformer3DModel(
            patch_size=config.dit_patch_size,
            num_attention_heads=config.dit_num_attention_heads,
            attention_head_dim=config.dit_attention_head_dim,
            in_channels=config.dit_in_channels,   # 16 (native T2V)
            out_channels=config.dit_out_channels,  # 16
            text_dim=config.conditioning_dim,
            freq_dim=config.dit_freq_dim,
            ffn_dim=config.dit_ffn_dim,
            num_layers=config.dit_num_layers,
            cross_attn_norm=config.dit_cross_attn_norm,
            qk_norm=config.dit_qk_norm,
            eps=config.dit_eps,
            image_dim=None,
            added_kv_proj_dim=None,
        )

    # ------------------------------------------------------------------
    # Weight loading (no modification needed — native 16ch)
    # ------------------------------------------------------------------

    def load_pretrained_wan(self, checkpoint_path: str):
        ckpt = load_file(checkpoint_path)
        converted = convert_wan_transformer_to_diffusers(dict(ckpt))
        state_dict = self.transformer.state_dict()
        loaded, mismatched = 0, 0

        for key, value in converted.items():
            if key in state_dict:
                if state_dict[key].shape == value.shape:
                    state_dict[key] = value
                    loaded += 1
                else:
                    print(f"  Shape mismatch: {key} — random init")
                    mismatched += 1

        self.transformer.load_state_dict(state_dict, strict=False)
        print(f"Wan-2.1 weights: {loaded} loaded, {mismatched} mismatched")

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        noisy_latent: torch.Tensor,
        timestep: torch.Tensor,
        vlm_hidden_states: torch.Tensor,
        vae_latent: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict flow velocity v_θ.

        VAE latent is concatenated TEMPORALLY (dim=2) before the noisy
        mask latent. VAE tokens get timestep=0 (clean reference), mask
        tokens get the actual timestep.

        Args:
            noisy_latent: (B, 16, 1, h, w) — z_t mask latent
            timestep: (B,) in [0, 1]
            vlm_hidden_states: (B, vlm_seq, 3584) — VLM conditions
            vae_latent: (B, 16, 1, h, w) — input image VAE latent

        Returns:
            Predicted velocity (B, 16, 1, h, w)
        """
        if vae_latent is not None:
            # Temporal concat: frame 0 = clean image VAE, frame 1 = noisy mask.
            model_input = torch.cat([vae_latent, noisy_latent], dim=2)

            # Per-token timestep:
            # After patch_embedding with patch=(1,2,2):
            #   frame 0 tokens = h/2 * w/2, frame 1 tokens = h/2 * w/2
            B = noisy_latent.shape[0]
            pph = noisy_latent.shape[-2] // self.cfg.dit_patch_size[1]
            ppw = noisy_latent.shape[-1] // self.cfg.dit_patch_size[2]
            tokens_per_frame = pph * ppw
            total_tokens = 2 * tokens_per_frame

            per_token_t = torch.zeros(B, total_tokens, device=timestep.device, dtype=timestep.dtype)
            # frame 0 (image VAE) stays 0; frame 1 (mask) gets actual timestep.
            per_token_t[:, tokens_per_frame:] = timestep[:, None]
            ts = per_token_t
        else:
            # No VAE: single frame
            model_input = noisy_latent
            ts = timestep

        # DiT forward
        output = self.transformer(
            hidden_states=model_input,
            timestep=ts,
            encoder_hidden_states=vlm_hidden_states,
            encoder_hidden_states_image=None,
        )

        out_sample = output.sample  # (B, 16, T, h, w)

        # Take only frame 1 (mask prediction) when using image VAE shortcut.
        if vae_latent is not None:
            out_sample = out_sample[:, :, 1:2, :, :]  # (B, 16, 1, h, w)

        return out_sample
