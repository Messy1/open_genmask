import unittest

import numpy as np

from scripts.eval import decoded_output_visualization, expand_ref_expressions


class RefExpressionExpansionTest(unittest.TestCase):
    def setUp(self):
        self.refs = [
            {
                "ref_id": 1,
                "sentences": [
                    {"sent_id": 11, "sent": "first one"},
                    {"sent_id": 12, "sent": "second one"},
                ],
            },
            {
                "ref_id": 2,
                "sentences": [{"sent_id": 21, "sent": "only one"}],
            },
        ]

    def test_first_expression_mode(self):
        samples = expand_ref_expressions(self.refs, "first")

        self.assertEqual([sample["sent_id"] for sample in samples], [11, 21])
        self.assertEqual(
            [sample["target"] for sample in samples],
            ["first one", "only one"],
        )

    def test_all_expression_mode(self):
        samples = expand_ref_expressions(self.refs, "all")

        self.assertEqual(
            [sample["sent_id"] for sample in samples],
            [11, 12, 21],
        )
        self.assertIs(samples[0]["ref"], self.refs[0])
        self.assertIs(samples[1]["ref"], self.refs[0])


class DecodedOutputVisualizationTest(unittest.TestCase):
    def setUp(self):
        self.decoded_rgb = np.array(
            [[[-1.0, 0.0, 1.0], [1.0, -1.0, -1.0]]],
            dtype=np.float32,
        )
        self.mask_gray = ((self.decoded_rgb + 1.0) / 2.0).mean(axis=-1)

    def test_channel_average_is_grayscale(self):
        image = decoded_output_visualization(
            self.decoded_rgb,
            self.mask_gray,
            channel_average=True,
        )
        pixels = np.asarray(image)
        self.assertTrue(np.array_equal(pixels[..., 0], pixels[..., 1]))
        self.assertTrue(np.array_equal(pixels[..., 1], pixels[..., 2]))

    def test_no_channel_average_preserves_rgb(self):
        image = decoded_output_visualization(
            self.decoded_rgb,
            self.mask_gray,
            channel_average=False,
        )
        pixels = np.asarray(image)
        self.assertFalse(np.array_equal(pixels[..., 0], pixels[..., 1]))
        self.assertEqual(pixels[0, 0].tolist(), [0, 127, 255])


if __name__ == "__main__":
    unittest.main()
