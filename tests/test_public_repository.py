import unittest
from pathlib import Path

from genmask.config import GenMaskConfig


ROOT = Path(__file__).resolve().parents[1]


class PublicRepositoryTest(unittest.TestCase):
    def test_default_paths_are_portable(self):
        config = GenMaskConfig()
        for value in (
            config.wan_model_path,
            config.vlm_model_path,
            config.data_root_coco,
            config.data_root_semantic,
            config.output_dir,
        ):
            self.assertFalse(Path(value).is_absolute(), value)

    def test_repository_contains_no_private_machine_paths(self):
        forbidden = (
            "/" + "home" + "/",
            "/" + "ssd" + "/",
            "/" + "share" + "/",
            "wanzhi" + "heng",
            "chenguang" + "yao",
        )
        suffixes = {".py", ".yaml", ".yml", ".md", ".toml", ".txt"}
        for path in ROOT.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in suffixes:
                continue
            text = path.read_text(encoding="utf-8")
            for marker in forbidden:
                self.assertNotIn(marker, text, f"{marker!r} found in {path}")


if __name__ == "__main__":
    unittest.main()
