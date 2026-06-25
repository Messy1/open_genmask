#!/usr/bin/env python3
"""Evaluate GenMask on RefCOCO or ADE20K.

Usage:
    python scripts/eval.py --checkpoint output/phase2/checkpoint-final.pt --threshold 0.3
"""

import argparse
import os
import sys
import json
import pickle
from datetime import datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.distributed as dist
import numpy as np
from PIL import Image
import torchvision.transforms.functional as TF
from pycocotools import mask as coco_mask
from tqdm import tqdm

from genmask.config import GenMaskConfig
from genmask.adapter import QwenToWanAdapter
from genmask.dit import GenMaskDiT
from genmask.inference.sampling import sample_mask_latent
from genmask.vae_utils import load_vae, encode_image, decode_latent
from genmask.vlm_encoder import VLMEncoder


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--threshold", type=float, default=0.3)
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=None,
        help=(
            "Evaluate multiple thresholds from one inference pass. "
            "Currently supported for RefCOCO-family datasets."
        ),
    )
    parser.add_argument("--batch_size", type=int, default=1,
                        help="Per-GPU eval batch size")
    parser.add_argument("--seed", type=int, default=42,
                        help="Base seed for deterministic per-sample noise")
    parser.add_argument("--num_steps", type=int, default=1,
                        help="Euler sampling steps; 1 is the original one-step inference")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument(
        "--expression_mode",
        type=str,
        default="all",
        choices=["first", "all"],
        help=(
            "RefCOCO evaluation unit. 'first' uses only the first expression "
            "for each ref; 'all' evaluates every expression independently."
        ),
    )
    parser.add_argument("--dataset", type=str, default="refcoco",
                        choices=[
                            "refcoco", "refcoco+", "refcocog",
                            "all_refcoco", "paper_refcoco", "ade20k", "voc",
                        ])
    parser.add_argument(
        "--coco_data_root",
        type=str,
        default="data/coco",
        help="COCO root containing ref/, train2014/, and COCO annotations.",
    )
    parser.add_argument("--split_by", type=str, default="unc")
    parser.add_argument("--split", type=str, default="val",
                        choices=["train", "val", "testA", "testB", "test"])
    parser.add_argument("--semantic_data_root", type=str, default="data",
                        help="Root containing the ADE20k directory")
    parser.add_argument(
        "--voc_data_root",
        type=str,
        default="data/VOCdevkit/VOC2012",
        help="PASCAL VOC2012 root containing JPEGImages and SegmentationClass",
    )
    parser.add_argument(
        "--ade_protocol",
        type=str,
        default="binary",
        choices=["binary", "semantic_argmax"],
        help=(
            "ADE20K evaluation protocol. 'binary' evaluates image-class pairs; "
            "'semantic_argmax' builds a full label map by querying only classes "
            "present in that image's GT."
        ),
    )
    parser.add_argument(
        "--voc_protocol",
        type=str,
        default="binary",
        choices=["binary", "semantic_argmax"],
        help="VOC2012 evaluation protocol; semantics match --ade_protocol.",
    )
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
    parser.add_argument("--output_dir", type=str, default="output/eval")
    parser.add_argument("--save_vis", action="store_true")
    parser.add_argument("--vis_samples", type=int, default=20)
    channel_group = parser.add_mutually_exclusive_group()
    channel_group.add_argument(
        "--channel_average",
        dest="channel_average",
        action="store_true",
        help="Show the channel-averaged grayscale score in visualization column 4.",
    )
    channel_group.add_argument(
        "--no_channel_average",
        dest="channel_average",
        action="store_false",
        help="Show the decoded RGB output in visualization column 4.",
    )
    parser.set_defaults(channel_average=True)
    return parser.parse_args()


def init_distributed():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return False, 0, 0, 1, torch.device("cuda")
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    return True, rank, local_rank, world_size, torch.device("cuda", local_rank)


def is_main_process(rank: int) -> bool:
    return rank == 0


def broadcast_object(obj: Any, src: int = 0):
    payload = [obj]
    dist.broadcast_object_list(payload, src=src)
    return payload[0]


def make_eval_dir(base_dir: str) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(base_dir) / f"eval_{timestamp}"
    suffix = 1
    while out_dir.exists():
        out_dir = Path(base_dir) / f"eval_{timestamp}_{suffix:02d}"
        suffix += 1
    out_dir.mkdir(parents=True, exist_ok=False)
    return str(out_dir)


def split_by_for_dataset(dataset: str, split_by_arg: str) -> str:
    if dataset == "refcocog" and split_by_arg == "unc":
        return "umd"
    return split_by_arg


def expand_ref_expressions(refs, expression_mode: str):
    samples = []
    for ref in refs:
        sentences = ref.get("sentences", [])
        if not sentences:
            continue
        selected = sentences[:1] if expression_mode == "first" else sentences
        for sentence in selected:
            samples.append({
                "ref": ref,
                "target": sentence["sent"],
                "sent_id": sentence.get("sent_id"),
            })
    return samples


def load_refcoco_samples(
    data_root: str,
    dataset: str,
    split_by: str,
    split: str,
    max_samples: int | None,
    expression_mode: str,
):
    ref_dir = os.path.join(data_root, "ref", dataset)
    ref_file = os.path.join(ref_dir, f"refs({split_by}).p")
    inst_file = os.path.join(ref_dir, "instances.json")
    img_dir = os.path.join(data_root, "train2014")

    with open(ref_file, "rb") as f:
        refs = pickle.load(f)
    with open(inst_file) as f:
        coco_data = json.load(f)

    ann_map = {a["id"]: a for a in coco_data["annotations"]}
    img_map = {i["id"]: i for i in coco_data["images"]}

    split_refs = [r for r in refs if r["split"] == split
                  and r["ann_id"] in ann_map
                  and r["image_id"] in img_map]
    valid = []
    for r in split_refs:
        path = os.path.join(img_dir, img_map[r["image_id"]]["file_name"])
        if os.path.exists(path):
            valid.append(r)

    samples = expand_ref_expressions(valid, expression_mode)
    if max_samples:
        samples = samples[:max_samples]
    return data_root, img_dir, ann_map, img_map, samples


def load_ade20k_samples(data_root: str, split: str, max_samples: int | None):
    if split != "val":
        raise ValueError("ADE20K evaluation currently supports only --split val.")

    base = Path(data_root) / "ADE20k"
    image_dir = base / "images" / "validation"
    mask_dir = base / "annotations" / "validation"
    object_info = base / "objectInfo150.txt"
    for required in (image_dir, mask_dir, object_info):
        if not required.exists():
            raise FileNotFoundError(f"Missing ADE20K path: {required}")

    class_map = {}
    with object_info.open() as f:
        for line_idx, line in enumerate(f):
            if line_idx == 0:
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 5:
                class_map[int(parts[0])] = parts[4].split(",")[0].strip()

    samples = []
    image_paths = sorted(
        path for path in image_dir.iterdir()
        if path.suffix.lower() in (".jpg", ".jpeg", ".png")
    )
    for image_path in image_paths:
        mask_path = mask_dir / f"{image_path.stem}.png"
        if not mask_path.exists():
            continue
        label_mask = np.array(Image.open(mask_path))
        for class_id in sorted(int(value) for value in np.unique(label_mask)):
            if class_id <= 0 or class_id not in class_map:
                continue
            samples.append({
                "image_path": str(image_path),
                "mask_path": str(mask_path),
                "image_id": image_path.stem,
                "class_id": class_id,
                "target": class_map[class_id],
            })
            if max_samples is not None and len(samples) >= max_samples:
                return samples, class_map
    return samples, class_map


def load_ade20k_images(data_root: str, split: str, max_samples: int | None):
    if split != "val":
        raise ValueError("ADE20K evaluation currently supports only --split val.")

    base = Path(data_root) / "ADE20k"
    image_dir = base / "images" / "validation"
    mask_dir = base / "annotations" / "validation"
    object_info = base / "objectInfo150.txt"
    for required in (image_dir, mask_dir, object_info):
        if not required.exists():
            raise FileNotFoundError(f"Missing ADE20K path: {required}")

    class_map = {}
    with object_info.open() as f:
        for line_idx, line in enumerate(f):
            if line_idx == 0:
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 5:
                class_map[int(parts[0])] = parts[4].split(",")[0].strip()

    samples = []
    image_paths = sorted(
        path for path in image_dir.iterdir()
        if path.suffix.lower() in (".jpg", ".jpeg", ".png")
    )
    for image_path in image_paths:
        mask_path = mask_dir / f"{image_path.stem}.png"
        if not mask_path.exists():
            continue
        label_mask = np.array(Image.open(mask_path))
        class_ids = sorted(
            int(value) for value in np.unique(label_mask)
            if int(value) > 0 and int(value) in class_map
        )
        if not class_ids:
            continue
        samples.append({
            "image_path": str(image_path),
            "mask_path": str(mask_path),
            "image_id": image_path.stem,
            "class_ids": class_ids,
        })
        if max_samples is not None and len(samples) >= max_samples:
            break
    return samples, class_map


VOC_CLASS_MAP = {
    0: "background",
    1: "aeroplane",
    2: "bicycle",
    3: "bird",
    4: "boat",
    5: "bottle",
    6: "bus",
    7: "car",
    8: "cat",
    9: "chair",
    10: "cow",
    11: "dining table",
    12: "dog",
    13: "horse",
    14: "motorbike",
    15: "person",
    16: "potted plant",
    17: "sheep",
    18: "sofa",
    19: "train",
    20: "tv monitor",
}


def load_voc_images(data_root: str, split: str, max_samples: int | None):
    if split not in ("train", "val"):
        raise ValueError("VOC2012 evaluation supports --split train or --split val.")

    base = Path(data_root)
    image_dir = base / "JPEGImages"
    mask_dir = base / "SegmentationClass"
    split_file = base / "ImageSets" / "Segmentation" / f"{split}.txt"
    for required in (image_dir, mask_dir, split_file):
        if not required.exists():
            raise FileNotFoundError(f"Missing VOC2012 path: {required}")

    samples = []
    with split_file.open() as f:
        image_ids = [line.strip() for line in f if line.strip()]
    for image_id in image_ids:
        image_path = image_dir / f"{image_id}.jpg"
        mask_path = mask_dir / f"{image_id}.png"
        if not image_path.exists() or not mask_path.exists():
            continue
        label_mask = np.array(Image.open(mask_path))
        class_ids = sorted(
            int(value) for value in np.unique(label_mask)
            if 1 <= int(value) <= 20
        )
        if not class_ids:
            continue
        samples.append({
            "image_path": str(image_path),
            "mask_path": str(mask_path),
            "image_id": image_id,
            "class_ids": class_ids,
        })
        if max_samples is not None and len(samples) >= max_samples:
            break
    return samples, VOC_CLASS_MAP


def load_voc_samples(data_root: str, split: str, max_samples: int | None):
    images, class_map = load_voc_images(data_root, split, None)
    samples = []
    for image_sample in images:
        for class_id in image_sample["class_ids"]:
            samples.append({
                "image_path": image_sample["image_path"],
                "mask_path": image_sample["mask_path"],
                "image_id": image_sample["image_id"],
                "class_id": class_id,
                "target": class_map[class_id],
            })
            if max_samples is not None and len(samples) >= max_samples:
                return samples, class_map
    return samples, class_map


def overlay_mask(image: Image.Image, mask: np.ndarray, color, alpha: float = 0.45) -> Image.Image:
    image_np = np.array(image.convert("RGB"))
    mask_bool = mask > 0
    color_np = np.array(color, dtype=np.float32)
    overlay = image_np.astype(np.float32).copy()
    overlay[mask_bool] = overlay[mask_bool] * (1.0 - alpha) + color_np * alpha
    return Image.fromarray(overlay.clip(0, 255).astype(np.uint8))


def decoded_output_visualization(
    decoded_rgb: np.ndarray,
    mask_gray: np.ndarray,
    channel_average: bool,
) -> Image.Image:
    """Render either the averaged score or the original decoded RGB output."""
    if channel_average:
        pixels = (mask_gray.clip(0, 1) * 255).astype(np.uint8)
        return Image.fromarray(pixels, mode="L").convert("RGB")

    pixels = (((decoded_rgb + 1.0) / 2.0).clip(0, 1) * 255).astype(np.uint8)
    return Image.fromarray(pixels, mode="RGB")


def save_visualization(
    out_dir,
    dataset,
    split_by,
    split,
    idx,
    img,
    gt,
    pred,
    mask_gray,
    decoded_rgb,
    channel_average,
    target,
    iou,
):
    vis_dir = Path(out_dir) / "vis"
    vis_dir.mkdir(parents=True, exist_ok=True)

    img_rgb = img.convert("RGB")
    gt_overlay = overlay_mask(img_rgb, gt, color=(0, 255, 0))
    pred_overlay = overlay_mask(img_rgb, pred, color=(255, 0, 0))
    decoded_output = decoded_output_visualization(
        decoded_rgb,
        mask_gray,
        channel_average,
    )

    w, h = img_rgb.size
    canvas = Image.new("RGB", (w * 4, h), color=(255, 255, 255))
    canvas.paste(img_rgb, (0, 0))
    canvas.paste(gt_overlay, (w, 0))
    canvas.paste(pred_overlay, (w * 2, 0))
    canvas.paste(decoded_output, (w * 3, 0))

    safe_target = "".join(c if c.isalnum() or c in "-_" else "_" for c in target[:48]).strip("_")
    filename = f"{dataset}_{split_by}_{split}_{idx:04d}_iou{iou:.3f}_{safe_target}.png"
    canvas.save(vis_dir / filename)


def colorize_label_map(label_map: np.ndarray) -> Image.Image:
    palette = np.zeros((256, 3), dtype=np.uint8)
    for class_id in range(1, 256):
        palette[class_id] = (
            (class_id * 37) % 255,
            (class_id * 67) % 255,
            (class_id * 97) % 255,
        )
    return Image.fromarray(palette[label_map.astype(np.uint8)], mode="RGB")


def save_semantic_visualization(
    out_dir: str,
    dataset: str,
    idx: int,
    image: Image.Image,
    gt: np.ndarray,
    pred: np.ndarray,
    confidence: np.ndarray,
    image_id: str,
    miou: float,
):
    vis_dir = Path(out_dir) / "vis"
    vis_dir.mkdir(parents=True, exist_ok=True)
    image_rgb = image.convert("RGB")
    gt_color = colorize_label_map(gt)
    pred_color = colorize_label_map(pred)
    confidence_img = Image.fromarray(
        (confidence.clip(0, 1) * 255).astype(np.uint8), mode="L"
    ).convert("RGB")

    width, height = image_rgb.size
    canvas = Image.new("RGB", (width * 4, height), color=(255, 255, 255))
    canvas.paste(image_rgb, (0, 0))
    canvas.paste(gt_color, (width, 0))
    canvas.paste(pred_color, (width * 2, 0))
    canvas.paste(confidence_img, (width * 3, 0))
    canvas.save(
        vis_dir / f"{dataset}_semantic_{idx:04d}_{image_id}_miou{miou:.3f}.png"
    )


def decode_gt_mask(ann, img_info, img_orig, image_size: int) -> np.ndarray:
    seg = ann["segmentation"]
    if isinstance(seg, list):
        h, w = img_info.get("height", img_orig.height), img_info.get("width", img_orig.width)
        rles = coco_mask.frPyObjects(seg, h, w)
        if len(rles) > 1:
            gt = coco_mask.decode(coco_mask.merge(rles))
        else:
            gt = coco_mask.decode(rles[0])
    else:
        gt = coco_mask.decode(seg)
    return np.array(Image.fromarray((gt * 255).astype(np.uint8)).resize(
        (image_size, image_size), Image.NEAREST))


def evaluate_dataset(
    args,
    config,
    vae,
    vlm,
    adapter,
    dit,
    dataset: str,
    split_by: str,
    split: str,
    out_dir: str,
    device: torch.device,
    distributed: bool,
    rank: int,
    world_size: int,
):
    data_root, img_dir, ann_map, img_map, valid = load_refcoco_samples(
        args.coco_data_root,
        dataset,
        split_by,
        split,
        args.max_samples,
        args.expression_mode,
    )
    del data_root

    thresholds = args.thresholds or [args.threshold]
    if is_main_process(rank):
        print(
            f"Evaluating {dataset}/{split_by}/{split}: {len(valid)} samples "
            f"(thresholds={thresholds}, batch_size={args.batch_size}, "
            f"world_size={world_size})..."
        )
    local_valid = valid[rank::world_size] if distributed else valid

    # ---- Evaluate ----
    local_stats = {
        threshold: {
            "ious": [],
            "intersection": 0.0,
            "union": 0.0,
            "records": [],
        }
        for threshold in thresholds
    }

    iterator = range(0, len(local_valid), args.batch_size)
    iterator = tqdm(iterator, total=(len(local_valid) + args.batch_size - 1) // args.batch_size, disable=not is_main_process(rank))
    for start in iterator:
        batch_samples = local_valid[start:start + args.batch_size]
        images = []
        gts = []
        targets = []
        global_indices = []
        sample_seeds = []
        for local_offset, sample in enumerate(batch_samples):
            global_idx = rank + (start + local_offset) * world_size if distributed else start + local_offset
            r = sample["ref"]
            img_info = img_map[r["image_id"]]
            img_orig = Image.open(os.path.join(img_dir, img_info["file_name"])).convert("RGB")
            img = img_orig.resize((args.image_size, args.image_size), Image.BILINEAR)
            ann = ann_map[r["ann_id"]]
            gt = decode_gt_mask(ann, img_info, img_orig, args.image_size)

            images.append(img)
            gts.append(gt)
            targets.append(sample["target"])
            global_indices.append(global_idx)
            seed_offset = (
                int(sample["sent_id"])
                if sample["sent_id"] is not None
                else int(global_idx)
            )
            sample_seeds.append(args.seed + seed_offset)

        img_t = torch.stack([TF.to_tensor(img) for img in images], dim=0) * 2 - 1
        img_t = img_t.unsqueeze(2).to(device=device, dtype=torch.bfloat16)

        with torch.no_grad():
            z_img = encode_image(vae, img_t)
            vlm_h = vlm.encode(images, targets).to(device=device)
            if adapter is not None:
                vlm_h = adapter(vlm_h.to(dtype=next(adapter.parameters()).dtype))
            eps = torch.cat([
                torch.randn(
                    z_img[i:i + 1].shape,
                    device=device,
                    dtype=z_img.dtype,
                    generator=torch.Generator(device=device).manual_seed(sample_seeds[i]),
                )
                for i in range(z_img.shape[0])
            ], dim=0)
            vae_latent = z_img if config.vae_injection == "temporal" else None
            z_mask = sample_mask_latent(
                dit,
                eps,
                vlm_h,
                vae_latent,
                timestep_scale=config.timestep_scale,
                num_steps=args.num_steps,
            )
            mask_rgb = decode_latent(vae, z_mask)
            mask_rgb = mask_rgb.squeeze(2).float().cpu().numpy().transpose(0, 2, 3, 1)

        for b, sample in enumerate(batch_samples):
            r = sample["ref"]
            mask_gray = ((mask_rgb[b] + 1) / 2).mean(axis=-1)
            gt_f = gts[b].astype(np.float32) / 255
            global_idx = global_indices[b]
            for threshold_idx, threshold in enumerate(thresholds):
                pred = (mask_gray > threshold).astype(np.uint8) * 255
                pred_f = pred.astype(np.float32) / 255
                intersection = float((gt_f * pred_f).sum())
                union = float(((gt_f + pred_f) > 0).sum())
                iou = intersection / union if union > 0 else 0
                stats = local_stats[threshold]
                stats["intersection"] += intersection
                stats["union"] += union
                stats["ious"].append(iou)

                # Avoid multiplying visualization output by the number of
                # thresholds. Visualize the first threshold only.
                if (
                    args.save_vis
                    and threshold_idx == 0
                    and global_idx < args.vis_samples
                ):
                    save_visualization(
                        out_dir, dataset, split_by, split, global_idx,
                        images[b], gts[b], pred, mask_gray, mask_rgb[b],
                        args.channel_average, targets[b], float(iou)
                    )
                stats["records"].append({
                    "dataset": dataset,
                    "split_by": split_by,
                    "split": split,
                    "image_id": r["image_id"],
                    "ann_id": r["ann_id"],
                    "sent_id": sample["sent_id"],
                    "target": targets[b],
                    "noise_seed": sample_seeds[b],
                    "threshold": threshold,
                    "iou": float(iou),
                    "intersection": intersection,
                    "union": union,
                    "global_index": global_idx,
                })

    gathered = [local_stats]
    if distributed:
        gathered = [None for _ in range(world_size)]
        dist.all_gather_object(gathered, local_stats)

    metrics_by_threshold = []
    for threshold in thresholds:
        all_ious = []
        all_records = []
        total_intersection = 0.0
        total_union = 0.0
        for part in gathered:
            stats = part[threshold]
            all_ious.extend(stats["ious"])
            all_records.extend(stats["records"])
            total_intersection += float(stats["intersection"])
            total_union += float(stats["union"])

        all_records.sort(key=lambda x: x["global_index"])
        if is_main_process(rank):
            threshold_tag = f"{threshold:.4f}".rstrip("0").rstrip(".")
            per_sample_path = os.path.join(
                out_dir,
                f"{dataset}_{split_by}_{split}_thr{threshold_tag}_per_sample.jsonl",
            )
            with open(per_sample_path, "w") as per_sample_f:
                for record in all_records:
                    per_sample_f.write(json.dumps(record) + "\n")

        metrics = {
            "dataset": dataset,
            "split_by": split_by,
            "split": split,
            "expression_mode": args.expression_mode,
            "num_samples": len(all_ious),
            "threshold": threshold,
            "miou": float(np.mean(all_ious)) if all_ious else 0.0,
            "oiou": float(total_intersection / total_union) if total_union > 0 else 0.0,
            "median_iou": float(np.median(all_ious)) if all_ious else 0.0,
            "best_iou": float(np.max(all_ious)) if all_ious else 0.0,
            "non_zero": int(sum(1 for iou in all_ious if iou > 0)),
            "intersection": total_intersection,
            "union": total_union,
        }
        metrics_by_threshold.append(metrics)
        if is_main_process(rank):
            print(
                f"{dataset}/{split_by}/{split} | threshold {threshold:.4f} | "
                f"mIoU {metrics['miou']:.4f} | "
                f"oIoU {metrics['oiou']:.4f} | "
                f"median {metrics['median_iou']:.4f} | "
                f"best {metrics['best_iou']:.4f} | "
                f"non-zero {metrics['non_zero']}/{metrics['num_samples']}"
            )
    return metrics_by_threshold


def evaluate_class_conditioned_semantic(
    args,
    config,
    vae,
    vlm,
    adapter,
    dit,
    out_dir: str,
    device: torch.device,
    distributed: bool,
    rank: int,
    world_size: int,
):
    dataset = args.dataset
    if dataset == "voc":
        samples, class_map = load_voc_samples(
            args.voc_data_root, args.split, args.max_samples
        )
    else:
        samples, class_map = load_ade20k_samples(
            args.semantic_data_root, args.split, args.max_samples
        )
    if is_main_process(rank):
        image_count = len({sample["image_id"] for sample in samples})
        print(
            f"Evaluating {dataset}/class_conditioned/{args.split}: "
            f"{len(samples)} image-class pairs from {image_count} images "
            f"(threshold={args.threshold}, batch_size={args.batch_size}, "
            f"world_size={world_size})..."
        )
    local_samples = samples[rank::world_size] if distributed else samples

    local_ious = []
    local_intersection = 0.0
    local_union = 0.0
    local_records = []
    local_per_class = {}

    iterator = range(0, len(local_samples), args.batch_size)
    iterator = tqdm(
        iterator,
        total=(len(local_samples) + args.batch_size - 1) // args.batch_size,
        disable=not is_main_process(rank),
    )
    for start in iterator:
        batch_samples = local_samples[start:start + args.batch_size]
        images = []
        gts = []
        valid_masks = []
        targets = []
        global_indices = []
        for local_offset, sample in enumerate(batch_samples):
            global_idx = (
                rank + (start + local_offset) * world_size
                if distributed else start + local_offset
            )
            image = Image.open(sample["image_path"]).convert("RGB")
            image = image.resize((args.image_size, args.image_size), Image.BILINEAR)
            label_mask = Image.open(sample["mask_path"])
            label_mask = label_mask.resize(
                (args.image_size, args.image_size), Image.NEAREST
            )
            label_array = np.array(label_mask)
            gt = (label_array == sample["class_id"]).astype(np.uint8) * 255
            valid_mask = label_array != 255 if dataset == "voc" else np.ones(
                label_array.shape, dtype=bool
            )

            images.append(image)
            gts.append(gt)
            valid_masks.append(valid_mask)
            targets.append(sample["target"])
            global_indices.append(global_idx)

        img_t = torch.stack([TF.to_tensor(image) for image in images], dim=0) * 2 - 1
        img_t = img_t.unsqueeze(2).to(device=device, dtype=torch.bfloat16)

        with torch.no_grad():
            z_img = encode_image(vae, img_t)
            vlm_h = vlm.encode(images, targets).to(device=device)
            if adapter is not None:
                vlm_h = adapter(vlm_h.to(dtype=next(adapter.parameters()).dtype))
            eps = torch.cat([
                torch.randn(
                    z_img[i:i + 1].shape,
                    device=device,
                    dtype=z_img.dtype,
                    generator=torch.Generator(device=device).manual_seed(
                        args.seed + int(global_indices[i])
                    ),
                )
                for i in range(z_img.shape[0])
            ], dim=0)
            vae_latent = z_img if config.vae_injection == "temporal" else None
            z_mask = sample_mask_latent(
                dit,
                eps,
                vlm_h,
                vae_latent,
                timestep_scale=config.timestep_scale,
                num_steps=args.num_steps,
            )
            mask_rgb = decode_latent(vae, z_mask)
            mask_rgb = (
                mask_rgb.squeeze(2).float().cpu().numpy().transpose(0, 2, 3, 1)
            )

        for batch_idx, sample in enumerate(batch_samples):
            mask_gray = ((mask_rgb[batch_idx] + 1) / 2).mean(axis=-1)
            pred = (mask_gray > args.threshold).astype(np.uint8) * 255
            gt_f = gts[batch_idx].astype(np.float32) / 255
            pred_f = pred.astype(np.float32) / 255
            valid_mask = valid_masks[batch_idx]
            intersection = float((gt_f[valid_mask] * pred_f[valid_mask]).sum())
            union = float(((gt_f[valid_mask] + pred_f[valid_mask]) > 0).sum())
            iou = intersection / union if union > 0 else 0.0

            local_ious.append(iou)
            local_intersection += intersection
            local_union += union
            class_id = sample["class_id"]
            class_stats = local_per_class.setdefault(
                class_id, {"ious": [], "intersection": 0.0, "union": 0.0}
            )
            class_stats["ious"].append(iou)
            class_stats["intersection"] += intersection
            class_stats["union"] += union

            global_idx = global_indices[batch_idx]
            if args.save_vis and global_idx < args.vis_samples:
                save_visualization(
                    out_dir, dataset, "class_conditioned", args.split, global_idx,
                    images[batch_idx], gts[batch_idx], pred, mask_gray,
                    mask_rgb[batch_idx], args.channel_average,
                    targets[batch_idx], float(iou),
                )
            local_records.append({
                "dataset": dataset,
                "protocol": "class_conditioned_binary",
                "split": args.split,
                "image_id": sample["image_id"],
                "class_id": class_id,
                "target": targets[batch_idx],
                "iou": float(iou),
                "intersection": intersection,
                "union": union,
                "global_index": global_idx,
            })

    local_result = {
        "ious": local_ious,
        "intersection": local_intersection,
        "union": local_union,
        "records": local_records,
        "per_class": local_per_class,
    }
    gathered = [local_result]
    if distributed:
        gathered = [None for _ in range(world_size)]
        dist.all_gather_object(gathered, local_result)

    all_ious = []
    all_records = []
    total_intersection = 0.0
    total_union = 0.0
    merged_per_class = {}
    for part in gathered:
        all_ious.extend(part["ious"])
        all_records.extend(part["records"])
        total_intersection += float(part["intersection"])
        total_union += float(part["union"])
        for class_id, stats in part["per_class"].items():
            merged = merged_per_class.setdefault(
                int(class_id), {"ious": [], "intersection": 0.0, "union": 0.0}
            )
            merged["ious"].extend(stats["ious"])
            merged["intersection"] += float(stats["intersection"])
            merged["union"] += float(stats["union"])

    all_records.sort(key=lambda record: record["global_index"])
    per_class_metrics = {}
    for class_id, stats in sorted(merged_per_class.items()):
        per_class_metrics[str(class_id)] = {
            "name": class_map[class_id],
            "num_samples": len(stats["ious"]),
            "miou": float(np.mean(stats["ious"])) if stats["ious"] else 0.0,
            "oiou": (
                float(stats["intersection"] / stats["union"])
                if stats["union"] > 0 else 0.0
            ),
        }

    if is_main_process(rank):
        per_sample_path = os.path.join(
            out_dir, f"{dataset}_class_conditioned_{args.split}_per_sample.jsonl"
        )
        with open(per_sample_path, "w") as per_sample_f:
            for record in all_records:
                per_sample_f.write(json.dumps(record) + "\n")

    class_mious = [stats["miou"] for stats in per_class_metrics.values()]
    metrics = {
        "dataset": dataset,
        "protocol": "class_conditioned_binary",
        "split_by": "class_conditioned",
        "split": args.split,
        "num_samples": len(all_ious),
        "num_images": len({record["image_id"] for record in all_records}),
        "num_classes": len(per_class_metrics),
        "threshold": args.threshold,
        "miou": float(np.mean(all_ious)) if all_ious else 0.0,
        "oiou": float(total_intersection / total_union) if total_union > 0 else 0.0,
        "class_miou": float(np.mean(class_mious)) if class_mious else 0.0,
        "median_iou": float(np.median(all_ious)) if all_ious else 0.0,
        "best_iou": float(np.max(all_ious)) if all_ious else 0.0,
        "non_zero": int(sum(iou > 0 for iou in all_ious)),
        "intersection": total_intersection,
        "union": total_union,
        "per_class": per_class_metrics,
    }
    if is_main_process(rank):
        print(
            f"{dataset}/class_conditioned/{args.split} | "
            f"pair mIoU {metrics['miou']:.4f} | "
            f"class mIoU {metrics['class_miou']:.4f} | "
            f"oIoU {metrics['oiou']:.4f} | "
            f"non-zero {metrics['non_zero']}/{metrics['num_samples']}"
        )
    return metrics


def evaluate_semantic_argmax(
    args,
    config,
    vae,
    vlm,
    adapter,
    dit,
    out_dir: str,
    device: torch.device,
    distributed: bool,
    rank: int,
    world_size: int,
):
    dataset = args.dataset
    if dataset == "voc":
        samples, class_map = load_voc_images(
            args.voc_data_root, args.split, args.max_samples
        )
        num_labels = 21
        eval_class_ids = np.arange(0, num_labels)
        protocol_name = "oracle_gt_classes_semantic_argmax"
    else:
        samples, class_map = load_ade20k_images(
            args.semantic_data_root, args.split, args.max_samples
        )
        num_labels = 151
        eval_class_ids = np.arange(1, num_labels)
        protocol_name = "oracle_gt_classes_semantic_argmax"
    if is_main_process(rank):
        num_queries = sum(len(sample["class_ids"]) for sample in samples)
        print(
            f"Evaluating {dataset}/oracle_semantic_argmax/{args.split}: "
            f"{len(samples)} images, {num_queries} class queries "
            f"(threshold={args.threshold}, class_batch_size={args.batch_size}, "
            f"world_size={world_size})..."
        )
        print(
            "Protocol note: candidates are restricted to classes present in each "
            "image's GT; this is not the official all-class semantic protocol."
        )
    local_samples = samples[rank::world_size] if distributed else samples

    local_confusion = np.zeros((num_labels, num_labels), dtype=np.int64)
    local_records = []

    iterator = enumerate(local_samples)
    iterator = tqdm(iterator, total=len(local_samples), disable=not is_main_process(rank))
    for local_idx, sample in iterator:
        global_idx = (
            rank + local_idx * world_size if distributed else local_idx
        )
        image_orig = Image.open(sample["image_path"]).convert("RGB")
        image = image_orig.resize(
            (args.image_size, args.image_size), Image.BILINEAR
        )
        gt_image = Image.open(sample["mask_path"]).resize(
            (args.image_size, args.image_size), Image.NEAREST
        )
        gt = np.array(gt_image, dtype=np.int64)
        class_ids = sorted(
            int(value) for value in np.unique(gt)
            if int(value) > 0 and int(value) in class_map
        )
        if not class_ids:
            continue

        img_t = (TF.to_tensor(image) * 2 - 1).unsqueeze(0).unsqueeze(2)
        img_t = img_t.to(device=device, dtype=torch.bfloat16)
        with torch.no_grad():
            z_img = encode_image(vae, img_t)
            generator = torch.Generator(device=device).manual_seed(
                args.seed + int(global_idx)
            )
            base_noise = torch.randn(
                z_img.shape,
                device=device,
                dtype=z_img.dtype,
                generator=generator,
            )

            score_chunks = []
            for class_start in range(0, len(class_ids), args.batch_size):
                chunk_ids = class_ids[class_start:class_start + args.batch_size]
                targets = [class_map[class_id] for class_id in chunk_ids]
                chunk_size = len(chunk_ids)
                repeated_images = [image] * chunk_size
                vlm_h = vlm.encode(repeated_images, targets).to(device=device)
                if adapter is not None:
                    vlm_h = adapter(
                        vlm_h.to(dtype=next(adapter.parameters()).dtype)
                    )

                eps = base_noise.repeat(chunk_size, 1, 1, 1, 1)
                vae_latent = (
                    z_img.repeat(chunk_size, 1, 1, 1, 1)
                    if config.vae_injection == "temporal" else None
                )
                z_mask = sample_mask_latent(
                    dit,
                    eps,
                    vlm_h,
                    vae_latent,
                    timestep_scale=config.timestep_scale,
                    num_steps=args.num_steps,
                )
                mask_rgb = decode_latent(vae, z_mask)
                mask_rgb = (
                    mask_rgb.squeeze(2)
                    .float()
                    .cpu()
                    .numpy()
                    .transpose(0, 2, 3, 1)
                )
                score_chunks.append(((mask_rgb + 1) / 2).mean(axis=-1))

        scores = np.concatenate(score_chunks, axis=0)
        winner_indices = scores.argmax(axis=0)
        confidence = scores.max(axis=0)
        class_id_array = np.asarray(class_ids, dtype=np.int64)
        pred = class_id_array[winner_indices]
        pred[confidence <= args.threshold] = 0

        if dataset == "voc":
            valid_gt = (gt >= 0) & (gt < num_labels) & (gt != 255)
        else:
            valid_gt = (gt > 0) & (gt < num_labels)
        encoded = gt[valid_gt] * num_labels + pred[valid_gt]
        image_confusion = np.bincount(
            encoded, minlength=num_labels * num_labels
        ).reshape(num_labels, num_labels)
        local_confusion += image_confusion

        all_tp = np.diag(image_confusion)
        all_fp = image_confusion.sum(axis=0) - all_tp
        all_fn = image_confusion.sum(axis=1) - all_tp
        tp = all_tp[eval_class_ids]
        fp = all_fp[eval_class_ids]
        fn = all_fn[eval_class_ids]
        union = tp + fp + fn
        present = union > 0
        image_ious = np.divide(
            tp,
            union,
            out=np.zeros_like(tp, dtype=np.float64),
            where=present,
        )
        image_miou = float(image_ious[present].mean()) if present.any() else 0.0
        pixel_total = int(image_confusion[eval_class_ids, :].sum())
        pixel_correct = int(tp.sum())

        local_records.append({
            "dataset": dataset,
            "protocol": protocol_name,
            "split": args.split,
            "image_id": sample["image_id"],
            "candidate_class_ids": class_ids,
            "num_candidates": len(class_ids),
            "miou": image_miou,
            "pixel_accuracy": pixel_correct / pixel_total if pixel_total else 0.0,
            "global_index": global_idx,
        })
        if args.save_vis and global_idx < args.vis_samples:
            save_semantic_visualization(
                out_dir,
                dataset,
                global_idx,
                image,
                gt,
                pred,
                confidence,
                sample["image_id"],
                image_miou,
            )

    local_result = {
        "confusion": local_confusion,
        "records": local_records,
    }
    gathered = [local_result]
    if distributed:
        gathered = [None for _ in range(world_size)]
        dist.all_gather_object(gathered, local_result)

    confusion = np.zeros_like(local_confusion)
    all_records = []
    for part in gathered:
        confusion += part["confusion"]
        all_records.extend(part["records"])
    all_records.sort(key=lambda record: record["global_index"])

    all_tp = np.diag(confusion).astype(np.float64)
    all_fp = confusion.sum(axis=0).astype(np.float64) - all_tp
    all_fn = confusion.sum(axis=1).astype(np.float64) - all_tp
    tp = all_tp[eval_class_ids]
    fp = all_fp[eval_class_ids]
    fn = all_fn[eval_class_ids]
    union = tp + fp + fn
    gt_pixels = confusion[eval_class_ids, :].sum(axis=1).astype(np.float64)
    valid_classes = union > 0
    class_ious = np.divide(
        tp, union, out=np.zeros_like(tp), where=valid_classes
    )
    class_accuracy = np.divide(
        tp, gt_pixels, out=np.zeros_like(tp), where=gt_pixels > 0
    )
    pixel_total = float(gt_pixels.sum())

    per_class = {}
    for metric_idx, class_id in enumerate(eval_class_ids):
        class_id = int(class_id)
        per_class[str(class_id)] = {
            "name": class_map[class_id],
            "iou": float(class_ious[metric_idx]),
            "accuracy": float(class_accuracy[metric_idx]),
            "gt_pixels": int(gt_pixels[metric_idx]),
            "intersection": int(tp[metric_idx]),
            "union": int(union[metric_idx]),
        }

    metrics = {
        "dataset": dataset,
        "protocol": protocol_name,
        "protocol_warning": (
            "Candidate classes are taken from each image's GT. This is easier "
            "than the official all-class semantic segmentation protocol."
        ),
        "split_by": "oracle_semantic_argmax",
        "split": args.split,
        "num_samples": len(all_records),
        "num_images": len(all_records),
        "num_classes": int(valid_classes.sum()),
        "threshold": args.threshold,
        "miou": (
            float(class_ious[valid_classes].mean())
            if valid_classes.any() else 0.0
        ),
        "oiou": float(tp.sum() / union.sum()) if union.sum() > 0 else 0.0,
        "pixel_accuracy": float(tp.sum() / pixel_total) if pixel_total > 0 else 0.0,
        "mean_accuracy": (
            float(class_accuracy[gt_pixels > 0].mean())
            if (gt_pixels > 0).any() else 0.0
        ),
        "median_iou": (
            float(np.median(class_ious[valid_classes]))
            if valid_classes.any() else 0.0
        ),
        "best_iou": (
            float(class_ious[valid_classes].max())
            if valid_classes.any() else 0.0
        ),
        "non_zero": int((class_ious[valid_classes] > 0).sum()),
        "intersection": float(tp.sum()),
        "union": float(union.sum()),
        "per_class": per_class,
        "confusion_matrix": confusion.tolist(),
    }

    if is_main_process(rank):
        per_image_path = os.path.join(
            out_dir, f"{dataset}_oracle_semantic_argmax_{args.split}_per_image.jsonl"
        )
        with open(per_image_path, "w") as per_image_f:
            for record in all_records:
                per_image_f.write(json.dumps(record) + "\n")
        print(
            f"{dataset}/oracle_semantic_argmax/{args.split} | "
            f"mIoU {metrics['miou']:.4f} | "
            f"oIoU {metrics['oiou']:.4f} | "
            f"pixel acc {metrics['pixel_accuracy']:.4f} | "
            f"mean acc {metrics['mean_accuracy']:.4f}"
        )
    return metrics


def main():
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch_size must be >= 1")
    if args.thresholds:
        args.thresholds = list(dict.fromkeys(args.thresholds))
        if any(threshold < 0.0 or threshold > 1.0 for threshold in args.thresholds):
            raise ValueError("All --thresholds values must be within [0, 1].")
        if args.dataset in ("ade20k", "voc"):
            raise ValueError(
                "--thresholds is currently supported only for RefCOCO-family datasets."
            )

    distributed, rank, local_rank, world_size, device = init_distributed()
    if is_main_process(rank):
        out_dir = make_eval_dir(args.output_dir)
    else:
        out_dir = None
    if distributed:
        out_dir = broadcast_object(out_dir, src=0)

    # ---- Load models ----
    config = GenMaskConfig()
    config.wan_model_path = args.wan_model_path
    config.vlm_model_path = args.vlm_model_path
    config.image_size = args.image_size
    config.vae_injection = args.vae_injection
    if args.adapter:
        config.conditioning_dim = config.dit_text_dim
        config.adapter_path = args.adapter

    if is_main_process(rank):
        print("=" * 60)
        print("GenMask evaluation")
        print(f"Output dir: {out_dir}")
        print(f"Checkpoint: {args.checkpoint}")
        print(f"Adapter: {args.adapter or 'none'}")
        print(f"Dataset: {args.dataset}")
        print(f"Image size: {args.image_size}")
        print(f"VAE injection: {args.vae_injection}")
        print(f"Batch size per GPU: {args.batch_size}")
        print(f"Distributed: {distributed} | world_size={world_size}")
        print("=" * 60)

    if is_main_process(rank):
        print("Loading VAE...")
    vae = load_vae(config.wan_model_path, device=str(device))

    if is_main_process(rank):
        print("Loading VLM...")
    vlm_device_map = {"": local_rank} if distributed else "auto"
    vlm = VLMEncoder(config.vlm_model_path, device_map=vlm_device_map)

    adapter = None
    if config.adapter_path:
        if is_main_process(rank):
            print(f"Loading adapter: {config.adapter_path}")
        adapter = QwenToWanAdapter(
            in_dim=config.vlm_hidden_size,
            out_dim=config.dit_text_dim,
            hidden_dim=config.adapter_hidden_dim,
        ).to(device)
        ckpt = torch.load(config.adapter_path, map_location="cpu")
        adapter.load_state_dict(ckpt.get("adapter_state_dict", ckpt), strict=True)
        adapter.eval().requires_grad_(False)

    if is_main_process(rank):
        print("Loading DiT...")
    dit = GenMaskDiT(config)
    dit = dit.bfloat16().to(device)
    dit.eval()
    dit.load_state_dict(torch.load(args.checkpoint, map_location="cpu")["model_state_dict"])

    if args.dataset == "ade20k":
        if args.split != "val":
            raise ValueError("ADE20K evaluation currently supports only --split val.")
        eval_jobs = [("ade20k", "class_conditioned", "val")]
    elif args.dataset == "voc":
        if args.split not in ("train", "val"):
            raise ValueError("VOC2012 evaluation supports --split train or --split val.")
        eval_jobs = [("voc", "class_conditioned", args.split)]
    elif args.dataset == "paper_refcoco":
        eval_jobs = [
            ("refcoco", "unc", "testA"),
            ("refcoco", "unc", "testB"),
            ("refcoco+", "unc", "testA"),
            ("refcoco+", "unc", "testB"),
            ("refcocog", "umd", "val"),
            ("refcocog", "umd", "test"),
        ]
    else:
        datasets = ["refcoco", "refcoco+", "refcocog"] if args.dataset == "all_refcoco" else [args.dataset]
        eval_jobs = []
        for dataset in datasets:
            split_by = split_by_for_dataset(dataset, args.split_by)
            split = args.split
            if dataset in ("refcoco", "refcoco+") and split == "test":
                raise ValueError(f"{dataset} uses testA/testB, not split='test'.")
            if dataset == "refcocog" and split in ("testA", "testB"):
                raise ValueError("refcocog uses split='val' or split='test', not testA/testB.")
            eval_jobs.append((dataset, split_by, split))

    all_metrics = []
    for dataset, split_by, split in eval_jobs:
        if dataset in ("ade20k", "voc"):
            protocol = (
                args.ade_protocol if dataset == "ade20k" else args.voc_protocol
            )
            if protocol == "semantic_argmax":
                all_metrics.append(evaluate_semantic_argmax(
                    args, config, vae, vlm, adapter, dit,
                    out_dir, device, distributed, rank, world_size,
                ))
            else:
                all_metrics.append(evaluate_class_conditioned_semantic(
                    args, config, vae, vlm, adapter, dit,
                    out_dir, device, distributed, rank, world_size,
                ))
        else:
            all_metrics.extend(evaluate_dataset(
                args, config, vae, vlm, adapter, dit, dataset, split_by, split,
                out_dir, device, distributed, rank, world_size
            ))

    aggregates = []
    if len(eval_jobs) > 1:
        thresholds = args.thresholds or [args.threshold]
        for threshold in thresholds:
            threshold_metrics = [
                metric for metric in all_metrics
                if metric.get("threshold") == threshold
            ]
            total = sum(metric["num_samples"] for metric in threshold_metrics)
            total_intersection = sum(
                metric["intersection"] for metric in threshold_metrics
            )
            total_union = sum(metric["union"] for metric in threshold_metrics)
            aggregate = {
                "dataset": "all_refcoco",
                "num_samples": total,
                "threshold": threshold,
                "miou": sum(
                    metric["miou"] * metric["num_samples"]
                    for metric in threshold_metrics
                ) / max(total, 1),
                "oiou": total_intersection / max(total_union, 1e-8),
                "non_zero": sum(
                    metric["non_zero"] for metric in threshold_metrics
                ),
                "intersection": total_intersection,
                "union": total_union,
            }
            aggregates.append(aggregate)
            if is_main_process(rank):
                print(
                    f"all_refcoco | threshold {threshold:.4f} | "
                    f"weighted mIoU {aggregate['miou']:.4f} | "
                    f"oIoU {aggregate['oiou']:.4f} | "
                    f"non-zero {aggregate['non_zero']}/{aggregate['num_samples']}"
                )

        if is_main_process(rank) and len(aggregates) > 1:
            best = max(aggregates, key=lambda metric: metric["miou"])
            print(
                f"Best threshold by weighted mIoU: {best['threshold']:.4f} "
                f"(mIoU {best['miou']:.4f}, oIoU {best['oiou']:.4f})"
            )

    aggregate = aggregates[0] if len(aggregates) == 1 else None
    threshold_search_best = None
    if args.thresholds:
        if aggregates:
            threshold_search_best = max(
                aggregates, key=lambda metric: metric["miou"]
            )
        else:
            threshold_search_best = max(
                all_metrics, key=lambda metric: metric["miou"]
            )
        if is_main_process(rank):
            print(
                f"Threshold search best: {threshold_search_best['threshold']:.4f} "
                f"(mIoU {threshold_search_best['miou']:.4f}, "
                f"oIoU {threshold_search_best['oiou']:.4f})"
            )

    result = {
        "checkpoint": args.checkpoint,
        "adapter": args.adapter,
        "wan_model_path": args.wan_model_path,
        "vlm_model_path": args.vlm_model_path,
        "coco_data_root": args.coco_data_root,
        "image_size": args.image_size,
        "vae_injection": args.vae_injection,
        "max_samples": args.max_samples,
        "expression_mode": args.expression_mode,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "num_steps": args.num_steps,
        "channel_average": args.channel_average,
        "world_size": world_size,
        "thresholds": args.thresholds or [args.threshold],
        "ade_protocol": args.ade_protocol,
        "voc_protocol": args.voc_protocol,
        "metrics": all_metrics,
        "aggregate": aggregate,
        "aggregates": aggregates,
        "threshold_search_best": threshold_search_best,
    }
    if is_main_process(rank):
        with open(os.path.join(out_dir, "metrics.json"), "w") as f:
            json.dump(result, f, indent=2)
        with open(os.path.join(out_dir, "summary.txt"), "w") as f:
            for m in all_metrics:
                if m.get("protocol") == "oracle_gt_classes_semantic_argmax":
                    f.write(
                        f"{m['dataset']}/{m['split_by']} | "
                        f"{m['split']} | mIoU {m['miou']:.4f} | "
                        f"oIoU {m['oiou']:.4f} | "
                        f"pixel acc {m['pixel_accuracy']:.4f} | "
                        f"mean acc {m['mean_accuracy']:.4f} | "
                        f"images {m['num_images']} | classes {m['num_classes']}\n"
                    )
                else:
                    f.write(
                        f"{m['dataset']}/{m['split_by']} | "
                        f"{m['split']} | threshold {m['threshold']:.4f} | "
                        f"mIoU {m['miou']:.4f} | oIoU {m['oiou']:.4f} | "
                        f"median {m['median_iou']:.4f} | "
                        f"best {m['best_iou']:.4f} | "
                        f"non-zero {m['non_zero']}/{m['num_samples']}\n"
                    )
            for aggregate_item in aggregates:
                f.write(
                    f"all_refcoco | threshold {aggregate_item['threshold']:.4f} | "
                    f"weighted mIoU {aggregate_item['miou']:.4f} | "
                    f"oIoU {aggregate_item['oiou']:.4f} | "
                    f"non-zero {aggregate_item['non_zero']}/"
                    f"{aggregate_item['num_samples']}\n"
                )
            if threshold_search_best:
                f.write(
                    f"best threshold {threshold_search_best['threshold']:.4f} | "
                    f"mIoU {threshold_search_best['miou']:.4f} | "
                    f"oIoU {threshold_search_best['oiou']:.4f}\n"
                )

        print(f"Saved eval results to: {out_dir}")
    if distributed:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
