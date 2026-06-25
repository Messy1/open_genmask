"""Timesteps sampling strategies for GenMask.

Implements Eq. 4-7 from the GenMask paper:
- Logit-normal sampling for generation (Eq. 4/5)
- Long-tailed sampling for segmentation (Eq. 6/7)
"""

import torch


def sample_timesteps_logit_normal(batch_size: int, device: str = "cuda") -> torch.Tensor:
    """Logit-normal timestep sampling for image generation (Eq. 4/5).

    This is the SD3-style sampling that emphasizes intermediate
    denoising steps. u ~ N(0, 1) → t = 1 / (1 + exp(-u)).

    Args:
        batch_size: Number of timesteps to sample.
        device: Target device.

    Returns:
        Tensor of shape (batch_size,) with values in [0, 1].
    """
    u = torch.randn(batch_size, device=device)
    t = 1.0 / (1.0 + torch.exp(-u))
    return t.clamp(0.0, 1.0)


def sample_timesteps_segmentation(
    batch_size: int, a: float = 0.05, device: str = "cuda"
) -> torch.Tensor:
    """Long-tailed timestep sampling for segmentation (Eq. 6/7).

    PDF: p(t) = 2a²t / (t² + a²)²
    Sampling via inverse CDF: t = sqrt(u / (1 - u)) * a,  u ~ U(0, 1)

    This distribution concentrates >90% probability mass in the
    high-noise region (t > 0.85), where binary mask features are
    most distinguishable.

    Args:
        batch_size: Number of timesteps to sample.
        a: Concentration parameter (0.05 in the paper, smaller = more extreme).
        device: Target device.

    Returns:
        Tensor of shape (batch_size,) with values in [0, 1].
    """
    u = torch.rand(batch_size, device=device)
    t = torch.sqrt(u / (1.0 - u)) * a
    return t.clamp(0.0, 1.0)


def sample_timesteps(
    batch_size: int, a: float = 0.05, device: str = "cuda"
) -> torch.Tensor:
    """Convenience wrapper: sample timesteps for segmentation task."""
    return sample_timesteps_segmentation(batch_size, a=a, device=device)
