"""验证 H5.10.4 的三组变量、正反序和帧龄分解，防止等待时间重复计入。"""
import unittest
from pathlib import Path
from unittest.mock import patch

from analyze_h5104 import add_timing
from analyze_h553 import POST
from benchmark_h5104 import MODES, ORDER, settings


class StabilityTest(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(
            ORDER,
            ORDER[::-1]
        )
        self.assertEqual(
            list(MODES.values()),
            [(0, 0), (1, 0), (1, 1)]
        )
        for suite in ("fixed", "camera"):
            reference = None
            for mode, (detector, graph) in MODES.items():
                with patch.object(
                    Path,
                    "is_file",
                    return_value=True
                ):
                    lines = settings(
                        Path("/tmp/h5104-test"),
                        mode,
                        suite
                    ).splitlines()
                lines.remove(f"    detector_cuda: {detector}")
                lines.remove(f"    detector_graph: {graph}")
                for field in ("graph: 1", "pose_graph: 0", "parallel: 1", "pose_cuda: 1"):
                    self.assertIn(
                        "    " + field,
                        lines
                    )
                if reference is None:
                    reference = lines
                self.assertEqual(
                    lines,
                    reference
                )

    def test_age(self):
        previous = dict.fromkeys(POST, 0)
        previous.update(frame=60, end_ms=100, progress_logged=0, capture_timestamp_ms=10)
        row = dict(
            end_ms=133,
            capture_timestamp_ms=43,
            read_age_ms=41,
            completion_age_ms=58,
            grab_ms=27,
            retrieve_ms=6,
            prepare_ms=3,
            queue_wait_ms=1,
            geometry_ms=0,
            pipeline_ms=13,
            acquire_ms=20
        )
        add_timing(
            row,
            previous,
            True
        )
        self.assertEqual(
            row["residual_ms"],
            0
        )
        self.assertEqual(
            row["interval_ms"],
            33
        )
        self.assertEqual(
            row["capture_gap_ms"],
            33
        )
