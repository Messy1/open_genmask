import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from genmask.training.dataset import SemanticSegDataset


class CocoStuffMappingTest(unittest.TestCase):
    def test_raw_png_ids_map_to_expected_classes(self):
        class_map = SemanticSegDataset.COCO_STUFF_CLASSES

        self.assertEqual(class_map[0], "person")
        self.assertEqual(class_map[1], "bicycle")
        self.assertEqual(class_map[17], "dog")
        self.assertEqual(class_map[94], "bridge")
        self.assertEqual(class_map[181], "wood")
        self.assertEqual(len(class_map), 142)
        for unused_raw_id in (11, 25, 28, 29, 44, 65, 67, 68, 70, 82, 90):
            self.assertNotIn(unused_raw_id, class_map)
        self.assertNotIn(255, class_map)

    def test_lisa_hyphenated_classes_are_ignored_before_raw_id_mapping(self):
        dataset_cls = SemanticSegDataset

        self.assertEqual(len(dataset_cls.COCO_STUFF_LISA_IGNORE_RAW_IDS), 29)
        for raw_id in dataset_cls.COCO_STUFF_LISA_IGNORE_RAW_IDS:
            self.assertNotIn(raw_id, dataset_cls.COCO_STUFF_CLASSES)

        self.assertNotIn(95, dataset_cls.COCO_STUFF_CLASSES)   # building-other
        self.assertNotIn(170, dataset_cls.COCO_STUFF_CLASSES)  # wall-brick
        self.assertNotIn(180, dataset_cls.COCO_STUFF_CLASSES)  # window-other

    def test_raw_zero_id_is_a_valid_person_mask(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_path = root / "image.jpg"
            mask_path = root / "mask.png"

            Image.new("RGB", (2, 2), color=(127, 127, 127)).save(image_path)
            Image.fromarray(
                np.array([[0, 0], [1, 255]], dtype=np.uint8),
                mode="L",
            ).save(mask_path)

            dataset = SemanticSegDataset.__new__(SemanticSegDataset)
            dataset.dataset_name = "coco-stuff"
            dataset.image_size = 2
            dataset.class_map = SemanticSegDataset.COCO_STUFF_CLASSES
            dataset.pairs = [(str(image_path), str(mask_path))]

            with patch("genmask.training.dataset.random.choice", return_value=0):
                sample = dataset[0]

            self.assertEqual(sample["target"], "person")
            np.testing.assert_array_equal(
                np.array(sample["mask"]),
                np.array([[255, 255], [0, 0]], dtype=np.uint8),
            )

    def test_ignored_only_sample_resamples_instead_of_returning_background(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            ignored_image = root / "ignored.jpg"
            ignored_mask = root / "ignored.png"
            valid_image = root / "valid.jpg"
            valid_mask = root / "valid.png"

            Image.new("RGB", (2, 2), color=(32, 32, 32)).save(ignored_image)
            Image.fromarray(
                np.full((2, 2), 95, dtype=np.uint8),  # building-other
                mode="L",
            ).save(ignored_mask)
            Image.new("RGB", (2, 2), color=(127, 127, 127)).save(valid_image)
            Image.fromarray(
                np.array([[0, 0], [255, 255]], dtype=np.uint8),
                mode="L",
            ).save(valid_mask)

            dataset = SemanticSegDataset.__new__(SemanticSegDataset)
            dataset.dataset_name = "coco-stuff"
            dataset.image_size = 2
            dataset.class_map = SemanticSegDataset.COCO_STUFF_CLASSES
            dataset.pairs = [
                (str(ignored_image), str(ignored_mask)),
                (str(valid_image), str(valid_mask)),
            ]

            sample = dataset[0]

            self.assertEqual(sample["target"], "person")
            self.assertNotEqual(sample["target"], "background")


class VocTrainAugTest(unittest.TestCase):
    def test_voc_trainaug_index_and_binary_mask(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir) / "VOCdevkit" / "VOC2012"
            image_dir = base / "JPEGImages"
            mask_dir = base / "SegmentationClassAug"
            split_dir = base / "ImageSets" / "Segmentation"
            image_dir.mkdir(parents=True)
            mask_dir.mkdir()
            split_dir.mkdir(parents=True)

            Image.new("RGB", (2, 2), color=(127, 127, 127)).save(
                image_dir / "sample.jpg"
            )
            Image.fromarray(
                np.array([[0, 2], [2, 255]], dtype=np.uint8),
                mode="L",
            ).save(mask_dir / "sample.png")
            (split_dir / "trainaug.txt").write_text("sample\n")

            dataset = SemanticSegDataset(
                data_root=temp_dir,
                dataset_name="voc",
                split="train",
                image_size=2,
            )
            sample = dataset[0]

            self.assertEqual(len(dataset), 1)
            self.assertEqual(sample["target"], "bicycle")
            np.testing.assert_array_equal(
                np.array(sample["mask"]),
                np.array([[0, 255], [255, 0]], dtype=np.uint8),
            )


if __name__ == "__main__":
    unittest.main()
