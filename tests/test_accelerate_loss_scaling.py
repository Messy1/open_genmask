import ast
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


class AccelerateLossScalingTest(unittest.TestCase):
    def test_backward_calls_do_not_manually_divide_loss(self):
        for relative_path in (
            "genmask/training/trainer.py",
            "scripts/train_adapter_stage1.py",
        ):
            source = (ROOT / relative_path).read_text()
            tree = ast.parse(source)
            backward_calls = [
                node
                for node in ast.walk(tree)
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "backward"
            ]

            self.assertTrue(backward_calls, relative_path)
            for call in backward_calls:
                self.assertTrue(call.args, relative_path)
                self.assertFalse(
                    isinstance(call.args[0], ast.BinOp)
                    and isinstance(call.args[0].op, ast.Div),
                    f"{relative_path} manually divides loss before backward",
                )


if __name__ == "__main__":
    unittest.main()
