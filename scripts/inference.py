#!/usr/bin/env python3
"""Inference script for GenMask segmentation.

Usage:
    python scripts/inference.py \
        --checkpoint output/checkpoint-8000.pt \
        --image path/to/image.jpg \
        --target "a person in a red shirt" \
        --output mask.png
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

# Add project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from genmask.config import GenMaskConfig
from genmask.inference.predictor import GenMaskPredictor


def parse_args():
    parser = argparse.ArgumentParser(description="GenMask segmentation inference")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to trained checkpoint.pt")
    parser.add_argument("--original_wan", action="store_true",
                        help="Use unfine-tuned Wan DiT weights instead of a GenMask checkpoint")
    parser.add_argument("--image", type=str, required=True,
                        help="Path to input image")
    parser.add_argument("--target", type=str, required=True,
                        help="Referring expression to segment")
    parser.add_argument("--output", type=str, default="mask_output.png",
                        help="Output mask path")
    parser.add_argument("--overlay", type=str, default=None,
                        help="If set, save overlay visualization to this path")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_steps", type=int, default=1,
                        help="Euler sampling steps; 1 is the original one-step inference")
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--vae_injection", type=str, default="temporal",
                        choices=["temporal", "none"])
    parser.add_argument("--adapter", type=str, default=None)
    parser.add_argument(
        "--wan_model_path",
        type=str,
        default="models/Wan2.1-T2V-1.3B",
    )
    parser.add_argument(
        "--vlm_model_path",
        type=str,
        default="models/Qwen2.5-VL-7B-Instruct",
    )
    parser.add_argument("--threshold", type=float, default=0.02)
    return parser.parse_args()


def overlay_mask(image: Image.Image, mask: np.ndarray, alpha: float = 0.5) -> Image.Image:
    """Overlay binary mask on original image with transparency."""
    image_np = np.array(image.convert("RGB"))
    mask_color = np.array([0, 255, 0], dtype=np.uint8)  # Green
    mask_3ch = np.stack([mask] * 3, axis=-1)  # (H, W, 3)
    overlay = np.where(mask_3ch > 128, mask_color, image_np)
    blended = (image_np * (1 - alpha) + overlay * alpha).astype(np.uint8)
    return Image.fromarray(blended)


def main():
    args = parse_args()

    config = GenMaskConfig()
    config.wan_model_path = args.wan_model_path
    config.vlm_model_path = args.vlm_model_path
    config.image_size = args.image_size
    config.vae_injection = args.vae_injection
    if args.adapter:
        config.conditioning_dim = config.dit_text_dim
        config.adapter_path = args.adapter

    print(f"Loading GenMask predictor...")
    predictor = GenMaskPredictor(config)
    if args.original_wan:
        predictor.load_original_wan()
    else:
        if args.checkpoint is None:
            raise ValueError("--checkpoint is required unless --original_wan is set")
        predictor.load_checkpoint(args.checkpoint)

    # Load and resize image
    image = Image.open(args.image).convert("RGB")
    image_resized = image.resize((args.image_size, args.image_size), Image.BILINEAR)

    print(f"Predicting mask for target: '{args.target}'")
    mask = predictor.predict(
        image_resized,
        args.target,
        num_steps=args.num_steps,
        seed=args.seed,
        threshold=args.threshold,
    )

    # Resize mask back to original size
    mask_pil = Image.fromarray(mask).resize(image.size, Image.NEAREST)
    mask_pil.save(args.output)
    print(f"Mask saved to: {args.output}")

    if args.overlay:
        overlay = overlay_mask(image, np.array(mask_pil))
        overlay.save(args.overlay)
        print(f"Overlay saved to: {args.overlay}")


if __name__ == "__main__":
    main()
