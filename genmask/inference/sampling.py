"""Sampling utilities for GenMask inference."""

import torch


@torch.no_grad()
def sample_mask_latent(
    dit,
    initial_noise: torch.Tensor,
    vlm_hidden: torch.Tensor,
    vae_latent: torch.Tensor | None,
    timestep_scale: float,
    num_steps: int = 1,
) -> torch.Tensor:
    """Sample a clean mask latent from noise.

    The trained Wan/GenMask convention predicts the noise-direction flow
    ``v = epsilon - z0``. Moving from pure noise to clean mask latent therefore
    integrates ``dz/dsigma = v`` from sigma=1 to sigma=0, equivalently
    ``z <- z - delta_sigma * v`` for a descending sigma schedule.

    Args:
        dit: GenMask DiT.
        initial_noise: (B, C, 1, H, W) initial mask noise.
        vlm_hidden: conditioning hidden states.
        vae_latent: optional clean image VAE latent for temporal-concat.
        timestep_scale: Wan timestep scale, usually 1000.
        num_steps: Euler sampling steps. ``1`` recovers the original one-step
            inference ``z0 = epsilon - v(epsilon, sigma=1)``.
    """
    if num_steps < 1:
        raise ValueError("num_steps must be >= 1")

    z = initial_noise
    batch = z.shape[0]
    sigmas = torch.linspace(1.0, 0.0, num_steps + 1, device=z.device, dtype=torch.float32)
    for i in range(num_steps):
        sigma = sigmas[i]
        next_sigma = sigmas[i + 1]
        delta = sigma - next_sigma
        model_t = torch.full((batch,), float(sigma * timestep_scale), device=z.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v_pred = dit(z, model_t, vlm_hidden, vae_latent=vae_latent)
        z = z - delta.to(dtype=z.dtype) * v_pred
    return z
