"""Flow Matching loss for GenMask segmentation."""

import torch
import torch.nn.functional as F

from genmask.sampling import sample_timesteps_segmentation
from genmask.vae_utils import encode_image


def flow_matching_loss(
    dit,
    vae,
    vlm_hidden_states: torch.Tensor,
    mask_gt: torch.Tensor,
    image_rgb: torch.Tensor,
    a: float = 0.05,
    timestep_scale: float = 1000.0,
    vae_injection: str = "temporal",
) -> torch.Tensor:
    """Original GenMask paper: noise-based Rectified Flow.

    z_t = sigma·ε + (1-sigma)·z_0
    v_target = ε - z_0

    Long-tailed timesteps (Eq. 6/7) emphasize high noise levels
    where binary mask features are most distinguishable.

    Args:
        dit: GenMaskDiT model.
        vae: Frozen AutoencoderKLWan.
        vlm_hidden_states: (B, seq, 3584) VLM conditions.
        mask_gt: (B, 3, 1, H, W) segmentation target image in [-1, 1].
            This is the original three-channel binary mask by default, or a
            foreground cutout when ``seg_target_type=foreground_cutout``.
        image_rgb: (B, 3, 1, H, W) input images in [-1, 1].
        a: Long-tailed concentration (default 0.05).

    Returns:
        Scalar MSE loss.
    """
    from genmask.sampling import sample_timesteps_segmentation

    B = mask_gt.shape[0]
    device = mask_gt.device

    # 1. Encode GT mask and input image to NORMALIZED VAE latent
    with torch.no_grad():
        z_0 = encode_image(vae, mask_gt, normalize=True)
        if vae_injection == "temporal":
            image_latent = encode_image(vae, image_rgb, normalize=True)
        elif vae_injection == "none":
            image_latent = None
        else:
            raise ValueError(f"Unsupported vae_injection: {vae_injection}")

    # 2. Sample noise and long-tailed timesteps
    epsilon = torch.randn_like(z_0)
    s = sample_timesteps_segmentation(B, a=a, device=device)
    s_exp = s[:, None, None, None, None].to(dtype=z_0.dtype)

    # 3. Noisy latent: z_t = (1-s)·ε + s·z_0
    # Paper Eq. 6/7 samples s (signal fraction), NOT noise fraction.
    # s is small (long-tailed), so (1-s) ≈ 1 → high noise.
    z_t = (1.0 - s_exp) * epsilon + s_exp * z_0
    model_t = (1.0 - s) * timestep_scale

    # 4. Predicted velocity
    v_pred = dit(z_t, model_t, vlm_hidden_states, vae_latent=image_latent)

    # 5. Target velocity follows Wan's pretrained flow convention.
    # With model_t proportional to noise level sigma, dz_sigma/dsigma = ε - z_0.
    v_target = epsilon - z_0

    loss = F.mse_loss(v_pred, v_target)
    return loss


def generation_loss(
    dit,
    vae,
    vlm_hidden_states: torch.Tensor,
    image_rgb: torch.Tensor,
    timestep_scale: float = 1000.0,
) -> torch.Tensor:
    """Compute Flow Matching loss for image generation.

    Uses logit-normal timesteps (SD3-style) emphasizing intermediate
    noise levels. No VAE latent injection needed for generation.

    Args:
        dit: GenMaskDiT model (trainable).
        vae: Frozen AutoencoderKLWan.
        vlm_hidden_states: (B, seq, 3584) VLM conditions (text prompt only).
        image_rgb: (B, 3, 1, H, W) target images in [-1, 1].

    Returns:
        Scalar MSE loss.
    """
    from genmask.sampling import sample_timesteps_logit_normal

    B = image_rgb.shape[0]
    device = image_rgb.device

    # 1. Encode target image to NORMALIZED VAE latent
    with torch.no_grad():
        z_0 = encode_image(vae, image_rgb, normalize=True)

    # 2. Sample noise and timesteps (logit-normal for generation)
    epsilon = torch.randn_like(z_0)
    t = sample_timesteps_logit_normal(B, device=device)
    t_exp = t[:, None, None, None, None].to(dtype=z_0.dtype)

    # 3. Noisy latent
    z_t = t_exp * epsilon + (1.0 - t_exp) * z_0

    # 4. Predicted velocity (no VAE latent injection for generation)
    model_t = t * timestep_scale
    v_pred = dit(z_t, model_t, vlm_hidden_states, vae_latent=None)

    # 5. Ground-truth velocity
    # Wan's pretrained generation model predicts the noise-direction flow.
    v_target = epsilon - z_0

    loss = F.mse_loss(v_pred, v_target)
    return loss
