"""One-step segmentation inference for GenMask.

Wan's native flow convention predicts v = epsilon - z0, so clean latent
reconstruction from pure noise is z0 = epsilon - v.
"""

import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from typing import List, Optional
import torchvision.transforms.functional as TF

from genmask.config import GenMaskConfig
from genmask.adapter import QwenToWanAdapter
from genmask.dit import GenMaskDiT
from genmask.inference.sampling import sample_mask_latent
from genmask.vae_utils import load_vae, encode_image, decode_latent
from genmask.vlm_encoder import VLMEncoder


class GenMaskPredictor:
    """One-step mask predictor for GenMask.

    Usage:
        predictor = GenMaskPredictor(config)
        predictor.load_checkpoint("checkpoint.pt")
        mask = predictor.predict(image, "a red car")
    """

    def __init__(self, config: GenMaskConfig):
        self.cfg = config
        self.device = torch.device("cuda")

        # Load frozen components
        self.vae = load_vae(config.wan_model_path)
        self.vlm = VLMEncoder(config.vlm_model_path)
        self.adapter = None
        if config.adapter_path:
            self.adapter = QwenToWanAdapter(
                in_dim=config.vlm_hidden_size,
                out_dim=config.dit_text_dim,
                hidden_dim=config.adapter_hidden_dim,
            ).cuda()
            ckpt = torch.load(config.adapter_path, map_location="cpu")
            self.adapter.load_state_dict(ckpt.get("adapter_state_dict", ckpt), strict=True)
            self.adapter.eval().requires_grad_(False)

        # Build DiT
        self.dit = GenMaskDiT(config)
        self.dit = self.dit.bfloat16().cuda()
        self.dit.eval()
        # Note: no pretrained Wan weights by default — load_checkpoint needed

    def load_checkpoint(self, path: str):
        """Load trained GenMask DiT weights."""
        ckpt = torch.load(path, map_location="cpu")
        self.dit.load_state_dict(ckpt["model_state_dict"])
        print(f"Loaded GenMask weights from {path}")

    def load_original_wan(self):
        """Load the unfine-tuned Wan DiT weights for a segmentation sanity check."""
        self.dit.load_pretrained_wan(f"{self.cfg.wan_model_path}/diffusion_pytorch_model.safetensors")
        self.dit = self.dit.bfloat16().cuda()
        self.dit.eval()
        print("Loaded original Wan DiT weights (no segmentation fine-tuning)")

    @torch.no_grad()
    def predict(
        self,
        image: Image.Image,
        target: str,
        num_steps: int = 1,
        seed: Optional[int] = None,
        threshold: float = 0.02,
    ) -> np.ndarray:
        """Predict a thresholded segmentation mask."""
        mask_gray = self.predict_gray(
            image=image,
            target=target,
            num_steps=num_steps,
            seed=seed,
        )
        return (mask_gray > threshold).astype(np.uint8) * 255

    @torch.no_grad()
    def predict_gray(
        self,
        image: Image.Image,
        target: str,
        num_steps: int = 1,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        """Predict the continuous decoded mask before thresholding."""
        # VLM condition
        vlm_hidden = self.vlm.encode([image], [target])
        vlm_hidden = vlm_hidden.to(device=self.device)
        if self.adapter is not None:
            vlm_hidden = self.adapter(vlm_hidden.to(dtype=next(self.adapter.parameters()).dtype))

        # VAE: encode input image for optional low-level shortcut and latent shape.
        img_tensor = TF.to_tensor(image).unsqueeze(0)
        img_tensor = img_tensor * 2.0 - 1.0
        img_tensor = img_tensor.unsqueeze(2).to(device=self.device, dtype=torch.bfloat16)
        z_img = encode_image(self.vae, img_tensor)
        vae_latent = z_img if self.cfg.vae_injection == "temporal" else None

        # Sample mask latent from pure noise. num_steps=1 recovers the original
        # one-step inference: v = ε - z0, therefore z0 = ε - v.
        B, C, T, Hl, Wl = z_img.shape
        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)
        epsilon = torch.randn(
            B, C, T, Hl, Wl,
            device=self.device,
            dtype=torch.bfloat16,
            generator=generator,
        )
        z_mask = sample_mask_latent(
            self.dit,
            epsilon,
            vlm_hidden,
            vae_latent,
            timestep_scale=self.cfg.timestep_scale,
            num_steps=num_steps,
        )

        # Decode
        mask_rgb = decode_latent(self.vae, z_mask)
        mask_rgb = mask_rgb.squeeze(0).squeeze(1)
        mask_rgb = (mask_rgb + 1.0) / 2.0
        mask_rgb = mask_rgb.clamp(0.0, 1.0)

        mask_gray = mask_rgb.float().mean(dim=0)
        return mask_gray.cpu().numpy()

    @torch.no_grad()
    def predict_batch(
        self,
        images: List[Image.Image],
        targets: List[str],
    ) -> List[np.ndarray]:
        """Predict masks for a batch of images."""
        masks = []
        for image, target in zip(images, targets):
            mask = self.predict(image, target)
            masks.append(mask)
        return masks
