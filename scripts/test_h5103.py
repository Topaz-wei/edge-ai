"""验证 H5.10.3 的回传开关独立，且不修改实例、算法或图设置。"""
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmark_h5103 import MODES, ORDER, settings


class PinnedResultsTest(unittest.TestCase):
    def test_factorial(self):
        self.assertEqual(
            set(MODES.values()),
            {(0, 0), (1, 0), (0, 1), (1, 1)}
        )
        for suite, modes in ORDER.items():
            baseline = None
            for mode in modes:
                with patch.object(
                    Path,
                    "is_file",
                    return_value=True
                ):
                    lines = settings(
                        Path("/tmp/h5103-test"),
                        mode,
                        suite
                    ).splitlines()
                detector, pose = MODES[mode]
                expected = [
                    f"    detector_pinned: {detector}",
                    f"    pose_pinned: {pose}"
                ]
                self.assertEqual(
                    [line for line in lines if "_pinned:" in line],
                    expected
                )
                other = [line for line in lines if line not in expected]
                if baseline is None:
                    baseline = other
                self.assertEqual(
                    other,
                    baseline
                )
                for field in (
                    "detector_cuda: 1", "pose_cuda: 1", "parallel: 1",
                    "pose_fixed_batches: 0", "detector_graph: 0", "pose_graph: 0", "graph: 1"
                ):
                    self.assertIn(
                        "    " + field,
                        other
                    )

    def test_order(self):
        for suite in ("fixed", "camera"):
            order = ORDER[suite]
            self.assertEqual(
                order,
                order[::-1]
            )
            for mode in set(order):
                self.assertEqual(
                    order.count(mode),
                    2
                )
