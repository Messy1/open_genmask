import unittest
from unittest.mock import patch

from genmask.config import GenMaskConfig
from genmask.training.trainer import GenMaskTrainer


class TrainerConfigValidationTest(unittest.TestCase):
    def test_adapter_is_required_for_dimension_projection(self):
        config = GenMaskConfig(
            conditioning_dim=4096,
            adapter_path=None,
        )
        with self.assertRaisesRegex(ValueError, "adapter_path is required"):
            GenMaskTrainer(config)

    def test_matching_dimensions_pass_preflight_validation(self):
        config = GenMaskConfig(
            conditioning_dim=3584,
            adapter_path=None,
        )
        with patch(
            "genmask.training.trainer.Accelerator",
            side_effect=RuntimeError("validation passed"),
        ):
            with self.assertRaisesRegex(RuntimeError, "validation passed"):
                GenMaskTrainer(config)


if __name__ == "__main__":
    unittest.main()
