import unittest

import torch

from genmask.training.targets import build_segmentation_target


class SegmentationTargetTest(unittest.TestCase):
    def test_binary_mask_target_matches_legacy_three_channel_encoding(self):
        image = torch.randn(2, 3, 1, 2, 3)
        mask = torch.tensor(
            [
                [[[[0.0, 1.0, 0.0], [1.0, 1.0, 0.0]]]],
                [[[[1.0, 0.0, 1.0], [0.0, 0.0, 1.0]]]],
            ]
        )

        target = build_segmentation_target(image, mask, "binary_mask")
        expected = (mask * 2.0 - 1.0).repeat(1, 3, 1, 1, 1)

        self.assertEqual(target.shape, image.shape)
        self.assertTrue(torch.equal(target, expected))

    def test_foreground_cutout_keeps_foreground_and_sets_background_to_black(self):
        image = torch.tensor(
            [[[[[-0.8, -0.4], [0.2, 0.6]]],
              [[[-0.6, -0.2], [0.4, 0.8]]],
              [[[-0.9, -0.1], [0.3, 0.9]]]]]
        )
        mask = torch.tensor([[[[[0.0, 1.0], [1.0, 0.0]]]]])

        target = build_segmentation_target(image, mask, "foreground_cutout")
        expected = mask * image + (1.0 - mask) * -1.0

        self.assertTrue(torch.equal(target, expected))
        self.assertTrue(torch.all(target[..., 0, 0] == -1.0))
        self.assertTrue(torch.all(target[..., 1, 1] == -1.0))
        self.assertTrue(torch.equal(target[..., 0, 1], image[..., 0, 1]))
        self.assertTrue(torch.equal(target[..., 1, 0], image[..., 1, 0]))

    def test_segmentation_target_rejects_unknown_type(self):
        image = torch.zeros(1, 3, 1, 2, 2)
        mask = torch.zeros(1, 1, 1, 2, 2)

        with self.assertRaisesRegex(ValueError, "Unsupported seg_target_type"):
            build_segmentation_target(image, mask, "unknown")


if __name__ == "__main__":
    unittest.main()
