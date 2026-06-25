"""Referring segmentation datasets for GenMask training.

Supports RefCOCO, RefCOCO+, RefCOCO-g with COCO 2014 images.
"""

import json
import pickle
import os
import random
from bisect import bisect_right
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from pycocotools import mask as coco_mask


class RefCOCODataset(Dataset):
    """Referring Expression Segmentation dataset (RefCOCO series).

    Each sample provides:
    - image: PIL Image
    - mask: PIL Image (binary, white=foreground)
    - target: str (referring expression)
    """

    REFCOCO_PATHS = {
        "refcoco": "refcoco",
        "refcoco+": "refcoco+",
        "refcocog": "refcocog",
    }

    def __init__(
        self,
        data_root: str = "data/coco",
        dataset_name: str = "refcoco",
        split: str = "train",
        split_by: str = "unc",
        image_size: int = 512,
        max_samples: Optional[int] = None,
    ):
        """
        Args:
            data_root: Root directory containing coco/ref/ and coco/train2014/
            dataset_name: One of "refcoco", "refcoco+", "refcocog"
            split: "train" or "val" or "test"
            split_by: "unc" (RefCOCO/RefCOCO+), "umd" or "google" (RefCOCOg)
            image_size: Target square image size for resizing.
            max_samples: If set, limit the dataset to this many samples.
        """
        self.data_root = data_root
        self.image_size = image_size
        self.dataset_name = dataset_name

        # Paths
        ref_dir = os.path.join(data_root, "ref", self.REFCOCO_PATHS[dataset_name])
        ref_file = os.path.join(ref_dir, f"refs({split_by}).p")
        inst_file = os.path.join(ref_dir, "instances.json")

        # Load referring expressions
        with open(ref_file, "rb") as f:
            refs = pickle.load(f)

        # Filter by split
        if split == "val":
            self.refs = [r for r in refs if r["split"] == "val"]
        elif split == "test":
            # RefCOCO has testA/testB; RefCOCOg has test
            self.refs = [r for r in refs if r["split"] in ("test", "testA", "testB")]
        else:
            self.refs = [r for r in refs if r["split"] == "train"]

        # Load COCO annotations
        with open(inst_file) as f:
            coco_data = json.load(f)

        # Build lookup: ann_id -> segmentation
        self.ann_id_to_ann: Dict[int, dict] = {}
        for ann in coco_data["annotations"]:
            self.ann_id_to_ann[ann["id"]] = ann

        # Build lookup: image_id -> file_name
        self.image_id_to_file: Dict[int, str] = {}
        for img in coco_data["images"]:
            self.image_id_to_file[img["id"]] = img["file_name"]

        # Image directory
        self.image_dir = os.path.join(data_root, "train2014")
        if not os.path.exists(self.image_dir):
            self.image_dir = os.path.join(data_root, "val2017")

        # Filter: keep refs with valid annotations and images
        valid_refs = []
        for ref in self.refs:
            ann_id = ref["ann_id"]
            image_id = ref["image_id"]
            if ann_id in self.ann_id_to_ann and image_id in self.image_id_to_file:
                img_path = os.path.join(self.image_dir, self.image_id_to_file[image_id])
                if os.path.exists(img_path):
                    valid_refs.append(ref)

        self.refs = valid_refs
        if max_samples is not None:
            self.refs = self.refs[:max_samples]

        print(f"RefCOCODataset [{dataset_name}/{split}/{split_by}]: "
              f"{len(self.refs)} samples")

    def _poly_to_mask(self, ann: dict, height: int, width: int) -> np.ndarray:
        """Convert COCO polygon segmentation to binary mask."""
        if "segmentation" not in ann or not ann["segmentation"]:
            return np.zeros((height, width), dtype=np.uint8)

        seg = ann["segmentation"]
        if isinstance(seg, list):
            # Polygon format
            rles = coco_mask.frPyObjects(seg, height, width)
            if len(rles) > 1:
                # Merge multiple polygons for same object
                mask = coco_mask.decode(coco_mask.merge(rles))
            else:
                mask = coco_mask.decode(rles[0])
            return mask.astype(np.uint8) * 255
        elif isinstance(seg, dict):
            # RLE format
            mask = coco_mask.decode(seg)
            return mask.astype(np.uint8) * 255
        return np.zeros((height, width), dtype=np.uint8)

    def __len__(self) -> int:
        return len(self.refs)

    def __getitem__(self, idx: int) -> Dict:
        ref = self.refs[idx]

        # Load image
        image_id = ref["image_id"]
        img_path = os.path.join(self.image_dir, self.image_id_to_file[image_id])
        image = Image.open(img_path).convert("RGB")

        # Load mask
        ann_id = ref["ann_id"]
        ann = self.ann_id_to_ann[ann_id]
        mask_np = self._poly_to_mask(ann, image.height, image.width)
        mask = Image.fromarray(mask_np, mode="L")

        # Resize to target size
        image = image.resize((self.image_size, self.image_size), Image.BILINEAR)
        mask = mask.resize((self.image_size, self.image_size), Image.NEAREST)

        # Pick a random referring sentence
        sentence = random.choice(ref["sentences"])["sent"]

        return {
            "image": image,
            "mask": mask,
            "target": sentence,
        }


class SemanticSegDataset(Dataset):
    """Semantic Segmentation dataset (ADE20K, COCO-stuff).

    Converts index masks to binary masks per class, following the
    LISA [28] reformatting approach used in GenMask.

    Uses lazy class sampling: images are pre-indexed, but the
    class choice happens at __getitem__ time for efficiency.

    Each sample provides:
    - image: PIL Image
    - mask: PIL Image (binary, white=foreground)
    - target: str (class name, e.g. "sky", "tree")
    """

    # The downloaded stuffthingmaps PNGs store the original COCO-Stuff class
    # IDs minus one. Keep the published category IDs readable here, then
    # convert them to the raw PNG IDs used by this dataset.
    COCO_STUFF_CATEGORY_ID_TO_NAME = {
        1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 5: "airplane",
        6: "bus", 7: "train", 8: "truck", 9: "boat", 10: "traffic light",
        11: "fire hydrant", 13: "stop sign", 14: "parking meter", 15: "bench",
        16: "bird", 17: "cat", 18: "dog", 19: "horse", 20: "sheep",
        21: "cow", 22: "elephant", 23: "bear", 24: "zebra", 25: "giraffe",
        26: "hat", 27: "backpack", 28: "umbrella", 29: "shoe", 30: "eye glasses",
        31: "handbag", 32: "tie", 33: "suitcase", 34: "frisbee", 35: "skis",
        36: "snowboard", 37: "sports ball", 38: "kite", 39: "baseball bat",
        40: "baseball glove", 41: "skateboard", 42: "surfboard", 43: "tennis racket",
        44: "bottle", 45: "plate", 46: "wine glass", 47: "cup", 48: "fork",
        49: "knife", 50: "spoon", 51: "bowl", 52: "banana", 53: "apple",
        54: "sandwich", 55: "orange", 56: "broccoli", 57: "carrot", 58: "hot dog",
        59: "pizza", 60: "donut", 61: "cake", 62: "chair", 63: "couch",
        64: "potted plant", 65: "bed", 66: "mirror", 67: "dining table",
        68: "window", 69: "desk", 70: "toilet", 71: "door", 72: "tv",
        73: "laptop", 74: "mouse", 75: "remote", 76: "keyboard", 77: "cell phone",
        78: "microwave", 79: "oven", 80: "toaster", 81: "sink", 82: "refrigerator",
        83: "blender", 84: "book", 85: "clock", 86: "vase", 87: "scissors",
        88: "teddy bear", 89: "hair drier", 90: "toothbrush", 91: "hair brush",
        92: "banner", 93: "blanket", 94: "branch", 95: "bridge", 96: "building-other",
        97: "bush", 98: "cabinet", 99: "cage", 100: "cardboard", 101: "carpet",
        102: "ceiling-other", 103: "ceiling-tile", 104: "cloth", 105: "clothes",
        106: "clouds", 107: "counter", 108: "cupboard", 109: "curtain",
        110: "desk-stuff", 111: "dirt", 112: "door-stuff", 113: "fence",
        114: "floor-marble", 115: "floor-other", 116: "floor-stone", 117: "floor-tile",
        118: "floor-wood", 119: "flower", 120: "fog", 121: "food-other",
        122: "fruit", 123: "furniture-other", 124: "grass", 125: "gravel",
        126: "ground-other", 127: "hill", 128: "house", 129: "leaves",
        130: "light", 131: "mat", 132: "metal", 133: "mirror-stuff",
        134: "moss", 135: "mountain", 136: "mud", 137: "napkin", 138: "net",
        139: "paper", 140: "pavement", 141: "pillow", 142: "plant-other",
        143: "plastic", 144: "platform", 145: "playing field", 146: "railing",
        147: "railroad", 148: "river", 149: "road", 150: "rock", 151: "roof",
        152: "rug", 153: "salad", 154: "sand", 155: "sea", 156: "shelf",
        157: "sky-other", 158: "skyscraper", 159: "snow", 160: "solid-other",
        161: "stairs", 162: "stone", 163: "straw", 164: "structural-other",
        165: "table", 166: "tent", 167: "textile-other", 168: "towel",
        169: "tree", 170: "vegetable", 171: "wall-brick", 172: "wall-concrete",
        173: "wall-other", 174: "wall-panel", 175: "wall-stone", 176: "wall-tile",
        177: "wall-wood", 178: "water-other", 179: "waterdrops", 180: "window-blind",
        181: "window-other", 182: "wood",
    }

    # LISA first turns every COCO-Stuff class whose canonical name contains
    # "-" into ignore label 255. Exclude those classes before translating the
    # published category IDs to the raw stuffthingmaps PNG IDs.
    COCO_STUFF_CLASSES = {}
    COCO_STUFF_LISA_IGNORE_RAW_IDS = set()
    for _category_id, _name in COCO_STUFF_CATEGORY_ID_TO_NAME.items():
        _raw_id = _category_id - 1
        if "-" in _name:
            COCO_STUFF_LISA_IGNORE_RAW_IDS.add(_raw_id)
        else:
            COCO_STUFF_CLASSES[_raw_id] = _name
    COCO_STUFF_LISA_IGNORE_RAW_IDS = frozenset(COCO_STUFF_LISA_IGNORE_RAW_IDS)

    # Unannotated holes in the original stuffthingmaps label space.
    COCO_STUFF_UNUSED_RAW_IDS = frozenset(
        (11, 25, 28, 29, 44, 65, 67, 68, 70, 82, 90)
    )
    for _unused_raw_id in COCO_STUFF_UNUSED_RAW_IDS:
        COCO_STUFF_CLASSES.pop(_unused_raw_id, None)
    del _category_id, _name, _raw_id, _unused_raw_id

    VOC_CLASSES = {
        1: "aeroplane", 2: "bicycle", 3: "bird", 4: "boat",
        5: "bottle", 6: "bus", 7: "car", 8: "cat", 9: "chair",
        10: "cow", 11: "dining table", 12: "dog", 13: "horse",
        14: "motorbike", 15: "person", 16: "potted plant",
        17: "sheep", 18: "sofa", 19: "train", 20: "tv monitor",
    }

    def __init__(
        self,
        data_root: str = "data",
        dataset_name: str = "ade20k",
        split: str = "train",
        image_size: int = 512,
        max_samples: Optional[int] = None,
    ):
        self.data_root = data_root
        self.dataset_name = dataset_name
        self.image_size = image_size

        if dataset_name == "ade20k":
            self._init_ade20k(data_root, split)
        elif dataset_name == "coco-stuff":
            self._init_coco_stuff(data_root, split)
        elif dataset_name == "voc":
            self._init_voc(data_root, split)
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")

        if max_samples is not None:
            self.pairs = self.pairs[:max_samples]

        print(f"SemanticSegDataset [{dataset_name}/{split}]: "
              f"{len(self.pairs)} images, {len(self.class_map)} classes")

    def _init_ade20k(self, data_root: str, split: str):
        """Index ADE20K — only scan file names, no mask reading."""
        base = os.path.join(data_root, "ADE20k")
        split_name = "training" if split == "train" else "validation"
        self.image_dir = os.path.join(base, "images", split_name)
        self.mask_dir = os.path.join(base, "annotations", split_name)

        # Load class mapping
        obj_file = os.path.join(base, "objectInfo150.txt")
        self.class_map = {}
        with open(obj_file) as f:
            for i, line in enumerate(f):
                if i == 0:
                    continue
                parts = line.strip().split("\t")
                if len(parts) >= 5:
                    idx = int(parts[0])
                    name = parts[4].split(",")[0].strip()
                    self.class_map[idx] = name

        # Index images (lazy: don't read masks yet)
        image_files = sorted(os.listdir(self.image_dir))
        self.pairs = []
        for f in image_files:
            if not f.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            name = os.path.splitext(f)[0]
            mask_path = os.path.join(self.mask_dir, name + ".png")
            img_path = os.path.join(self.image_dir, f)
            if os.path.exists(mask_path):
                self.pairs.append((img_path, mask_path))

    def _init_coco_stuff(self, data_root: str, split: str):
        """Index COCO-stuff — only scan file names."""
        base = os.path.join(data_root, "coco-stuff")
        split_name = "train2017" if split == "train" else "val2017"
        self.image_dir = os.path.join(base, "images", split_name)
        self.mask_dir = os.path.join(base, "annotations", split_name)
        self.class_map = self.COCO_STUFF_CLASSES

        image_files = sorted(os.listdir(self.image_dir))
        self.pairs = []
        for f in image_files:
            if not f.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            name = os.path.splitext(f)[0]
            mask_path = os.path.join(self.mask_dir, name + ".png")
            img_path = os.path.join(self.image_dir, f)
            if os.path.exists(mask_path):
                self.pairs.append((img_path, mask_path))

    def _init_voc(self, data_root: str, split: str):
        """Index PASCAL VOC2012 trainaug or the official validation split."""
        base = os.path.join(data_root, "VOCdevkit", "VOC2012")
        self.image_dir = os.path.join(base, "JPEGImages")
        if split == "train":
            split_file = os.path.join(
                base, "ImageSets", "Segmentation", "trainaug.txt"
            )
            self.mask_dir = os.path.join(base, "SegmentationClassAug")
        elif split == "val":
            split_file = os.path.join(
                base, "ImageSets", "Segmentation", "val.txt"
            )
            self.mask_dir = os.path.join(base, "SegmentationClass")
        else:
            raise ValueError("VOC semantic segmentation supports train or val")

        for required_path in (self.image_dir, self.mask_dir, split_file):
            if not os.path.exists(required_path):
                raise FileNotFoundError(f"Missing VOC path: {required_path}")

        self.class_map = self.VOC_CLASSES
        with open(split_file) as file:
            image_ids = [line.strip() for line in file if line.strip()]

        self.pairs = []
        for image_id in image_ids:
            img_path = os.path.join(self.image_dir, image_id + ".jpg")
            mask_path = os.path.join(self.mask_dir, image_id + ".png")
            if os.path.exists(img_path) and os.path.exists(mask_path):
                self.pairs.append((img_path, mask_path))

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Dict:
        for offset in range(len(self.pairs)):
            img_path, mask_path = self.pairs[(idx + offset) % len(self.pairs)]
            full_mask = np.array(Image.open(mask_path))
            # ADE20K's class map starts at 1, while raw COCO-Stuff PNGs use 0
            # for person. Membership in class_map handles both conventions and
            # ignores LISA-filtered classes and unlabeled pixels such as 255.
            classes = [
                int(c) for c in np.unique(full_mask)
                if int(c) in self.class_map
            ]
            if classes:
                break
        else:
            raise RuntimeError(
                "No valid semantic classes found after scanning the dataset "
                "with the configured ignore rules"
            )

        image = Image.open(img_path).convert("RGB")
        cls_id = random.choice(classes)
        binary_mask = (full_mask == cls_id).astype(np.uint8) * 255
        target = self.class_map[cls_id]

        mask = Image.fromarray(binary_mask, mode="L")

        # Resize
        image = image.resize((self.image_size, self.image_size), Image.BILINEAR)
        mask = mask.resize((self.image_size, self.image_size), Image.NEAREST)

        return {
            "image": image,
            "mask": mask,
            "target": target,
        }


class GenerationDataset(Dataset):
    """Text-to-image generation dataset (COCO Captions).

    Provides image-caption pairs for the generation task.
    Generation uses standard Flow Matching with logit-normal
    timesteps (like SD3), no VAE latent injection.

    Each sample:
    - image: PIL Image
    - target: str (caption)
    - task: str = "generation"
    """

    def __init__(
        self,
        data_root: str = "data/coco",
        split: str = "train",
        image_size: int = 256,
        max_samples: Optional[int] = None,
    ):
        self.data_root = data_root
        self.image_size = image_size

        # Load captions
        caption_file = os.path.join(data_root, "annotations", f"captions_{split}2017.json")
        with open(caption_file) as f:
            coco_data = json.load(f)

        # Build image_id → file_name mapping
        self.id_to_file = {img["id"]: img["file_name"] for img in coco_data["images"]}

        # Build samples: (image_path, caption)
        self.samples = []
        for ann in coco_data["annotations"]:
            image_id = ann["image_id"]
            if image_id in self.id_to_file:
                img_path = os.path.join(data_root, f"{split}2017", self.id_to_file[image_id])
                if os.path.exists(img_path):
                    self.samples.append({
                        "image_path": img_path,
                        "caption": ann["caption"],
                    })

        if max_samples is not None:
            self.samples = self.samples[:max_samples]

        print(f"GenerationDataset [coco/{split}]: {len(self.samples)} samples")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        s = self.samples[idx]
        image = Image.open(s["image_path"]).convert("RGB")
        image = image.resize((self.image_size, self.image_size), Image.BILINEAR)
        return {
            "image": image,
            "target": s["caption"],
            "task": "generation",
        }


class ConcatDataset(Dataset):
    """Concatenate datasets and traverse every sample once per epoch.

    Dataset proportions follow their natural sizes. Shuffling and distributed
    rank sharding are handled by the DataLoader sampler.
    """

    def __init__(self, datasets: List[Dataset], mix_ratios: Optional[List[float]] = None):
        if not datasets:
            raise ValueError("ConcatDataset requires at least one dataset")
        if mix_ratios is not None:
            raise ValueError(
                "ConcatDataset no longer supports random mix_ratios; use a "
                "dedicated sampler for weighted dataset mixing"
            )
        self.datasets = datasets
        self.lengths = [len(ds) for ds in datasets]
        self.cumulative_sizes = np.cumsum(self.lengths).tolist()
        self.total = self.cumulative_sizes[-1]
        natural_ratios = [length / self.total for length in self.lengths]

        print(f"ConcatDataset: {len(datasets)} datasets, "
              f"natural_ratios={[f'{r:.3f}' for r in natural_ratios]}, "
              f"total={self.total} samples")

    def __len__(self) -> int:
        return self.total

    def __getitem__(self, idx: int) -> Dict:
        if idx < 0:
            idx += self.total
        if idx < 0 or idx >= self.total:
            raise IndexError(
                f"ConcatDataset index {idx} out of range for length {self.total}"
            )

        ds_idx = bisect_right(self.cumulative_sizes, idx)
        previous_size = 0 if ds_idx == 0 else self.cumulative_sizes[ds_idx - 1]
        sample_idx = idx - previous_size
        return self.datasets[ds_idx][sample_idx]


def collate_fn(batch: List[Dict]) -> Dict[str, List]:
    """Custom collate: keeps PIL Images in lists (no stacking)."""
    result = {
        "image": [item["image"] for item in batch],
        "target": [item["target"] for item in batch],
    }
    # Masks only present for segmentation batches
    if "mask" in batch[0]:
        result["mask"] = [item["mask"] for item in batch]
    if "task" in batch[0]:
        result["task"] = [item["task"] for item in batch]
    return result
