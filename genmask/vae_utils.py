"""VAE loading and encoding/decoding utilities for GenMask.

CRITICAL: Wan VAE latents must be normalized channel-wise before
being fed to the DiT. The latents_mean and latents_std are per-channel
statistics from the original Wan-2.1 training.
"""

import torch
import torch.nn as nn
from diffusers import AutoencoderKLWan


def load_vae(model_path: str, device: str = "cuda") -> AutoencoderKLWan:
    """Load the Wan-2.1 VAE from a single .pth file."""
    import os
    vae_path = os.path.join(model_path, "Wan2.1_VAE.pth")
    if not os.path.exists(vae_path):
        raise FileNotFoundError(f"VAE checkpoint not found at {vae_path}")

    vae = AutoencoderKLWan.from_single_file(vae_path, torch_dtype=torch.bfloat16)
    vae = vae.to(device)
    vae.eval()
    for p in vae.parameters():
        p.requires_grad = False
    return vae


def get_latent_stats(vae: AutoencoderKLWan, device: str = "cuda"):
    """Get per-channel latent normalization stats."""
    mean = torch.tensor(vae.config.latents_mean, device=device, dtype=torch.float32)
    std = torch.tensor(vae.config.latents_std, device=device, dtype=torch.float32)
    return mean, std


def normalize_latent(z: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """Normalize latent for DiT input: z_norm = (z - mean) / std."""
    m = mean.view(1, -1, 1, 1, 1).to(dtype=z.dtype, device=z.device)
    s = std.view(1, -1, 1, 1, 1).to(dtype=z.dtype, device=z.device)
    return (z - m) * (1.0 / s)


def denormalize_latent(z_norm: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """Denormalize latent before VAE decode: z = z_norm * std + mean."""
    m = mean.view(1, -1, 1, 1, 1).to(dtype=z_norm.dtype, device=z_norm.device)
    s = std.view(1, -1, 1, 1, 1).to(dtype=z_norm.dtype, device=z_norm.device)
    return z_norm * s + m


@torch.no_grad()
def encode_image(vae: AutoencoderKLWan, image: torch.Tensor, normalize: bool = True) -> torch.Tensor:
    """Encode an RGB image or binary mask into normalized VAE latent space.

    Args:
        vae: AutoencoderKLWan model.
        image: Tensor of shape (B, 3, 1, H, W), values in [-1, 1].
        normalize: If True, apply per-channel normalization for DiT.

    Returns:
        Latent tensor of shape (B, 16, 1, H//8, W//8), normalized.
    """
    z = vae.encode(image).latent_dist.mode()
    if normalize:
        mean, std = get_latent_stats(vae, device=z.device)
        z = normalize_latent(z, mean, std)
    return z


@torch.no_grad()
def decode_latent(vae: AutoencoderKLWan, latent: torch.Tensor, denormalize: bool = True) -> torch.Tensor:
    """Decode a VAE latent back to RGB pixel space.

    Args:
        vae: AutoencoderKLWan model.
        latent: Tensor of shape (B, 16, 1, H//8, W//8), normalized for DiT.
        denormalize: If True, apply per-channel denormalization before decode.

    Returns:
        RGB image tensor of shape (B, 3, 1, H, W), values in [-1, 1].
    """
    z = latent
    if denormalize:
        mean, std = get_latent_stats(vae, device=z.device)
        z = denormalize_latent(z, mean, std)
    return vae.decode(z).sample
