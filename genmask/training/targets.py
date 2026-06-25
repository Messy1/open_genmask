"""Segmentation target construction for latent flow matching."""

import torch


SEGMENTATION_TARGET_TYPES = ("binary_mask", "foreground_cutout")


def build_segmentation_target(
    image_rgb: torch.Tensor,
    mask: torch.Tensor,
    target_type: str,
) -> torch.Tensor:
    """Build a three-channel VAE target in the ``[-1, 1]`` pixel range.

    Args:
        image_rgb: Input image with shape ``(B, 3, T, H, W)`` in ``[-1, 1]``.
        mask: Binary mask with shape ``(B, 1, T, H, W)`` in ``[0, 1]``.
        target_type: ``binary_mask`` for the original GenMask target, or
            ``foreground_cutout`` to retain foreground RGB and set background
            pixels to black (``-1`` in the VAE input range).
    """
    if target_type not in SEGMENTATION_TARGET_TYPES:
        raise ValueError(
            f"Unsupported seg_target_type={target_type!r}; expected one of "
            f"{SEGMENTATION_TARGET_TYPES}"
        )
    if image_rgb.ndim != 5 or image_rgb.shape[1] != 3:
        raise ValueError(
            "image_rgb must have shape (B, 3, T, H, W), got "
            f"{tuple(image_rgb.shape)}"
        )
    if mask.ndim != 5 or mask.shape[1] != 1:
        raise ValueError(
            "mask must have shape (B, 1, T, H, W), got "
            f"{tuple(mask.shape)}"
        )
    if image_rgb.shape[0] != mask.shape[0] or image_rgb.shape[2:] != mask.shape[2:]:
        raise ValueError(
            "image_rgb and mask batch/temporal/spatial dimensions must match: "
            f"{tuple(image_rgb.shape)} vs {tuple(mask.shape)}"
        )

    mask = mask.to(device=image_rgb.device, dtype=image_rgb.dtype).clamp(0.0, 1.0)
    if target_type == "binary_mask":
        return (mask * 2.0 - 1.0).expand(-1, 3, -1, -1, -1)

    black = torch.full_like(image_rgb, -1.0)
    return mask * image_rgb + (1.0 - mask) * black
