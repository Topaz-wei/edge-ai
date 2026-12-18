"""检查 H5.7 的测试顺序与实际 Graph 状态，避免把回退当成图回放。"""
import tempfile
import unittest
from pathlib import Path

from benchmark_h57 import MODES, ORDERS, measure


class GraphBenchmarkTest(unittest.TestCase):
    def test_positions(self):
        for position in range(len(MODES)):
            seen = {order.split()[position] for order in ORDERS}
            self.assertEqual(
                seen,
                set(MODES)
            )

    def test_partial_or_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            prefix = Path(directory) / "gpu-both-1"
            for log in (
                "Hand graphs detector=1 pose_batches=0",
                "Hand graphs detector=0 pose_batches=4",
                "RTMPose Graph fallback\nHand graphs detector=1 pose_batches=4"
            ):
                prefix.with_suffix(".log").write_text(log)
                with self.assertRaisesRegex(
                    ValueError,
                    "Graph setting mismatch"
                ):
                    measure(
                        prefix,
                        "both"
                    )
