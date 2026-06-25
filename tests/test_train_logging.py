import io
import unittest
from contextlib import contextmanager

from scripts.train import TeeStream, accumulation_sync_context


class TeeStreamTest(unittest.TestCase):
    def test_writes_and_flushes_both_streams(self):
        terminal = io.StringIO()
        log_file = io.StringIO()
        stream = TeeStream(terminal, log_file)

        written = stream.write("Step 10 | Loss: 0.1\n")
        stream.flush()

        self.assertEqual(written, len("Step 10 | Loss: 0.1\n"))
        self.assertEqual(terminal.getvalue(), "Step 10 | Loss: 0.1\n")
        self.assertEqual(log_file.getvalue(), "Step 10 | Loss: 0.1\n")


class AccumulationSyncContextTest(unittest.TestCase):
    def test_only_final_micro_batch_synchronizes(self):
        class FakeAccelerator:
            def __init__(self):
                self.no_sync_calls = 0

            @contextmanager
            def no_sync(self, model):
                self.no_sync_calls += 1
                yield

        accelerator = FakeAccelerator()
        model = object()
        for accum_idx in range(4):
            with accumulation_sync_context(
                accelerator, model, accum_idx, accumulation_steps=4
            ):
                pass

        self.assertEqual(accelerator.no_sync_calls, 3)


if __name__ == "__main__":
    unittest.main()
