"""验证 H5.10 三种配置只改变待测路径，零手和多批次不会错误重置形状。"""
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmark_h510 import MODES, batch_changes, settings


class TimelineTest(unittest.TestCase):
    def test_switch(self):
        counts = [0, 1, 2, 0, 2, 1, 4, 5, 1, 0, 2]
        self.assertEqual(
            [i for i, changed in enumerate(batch_changes(counts)) if changed],
            [2, 5, 6, 10]
        )

    def test_settings(self):
        for suite in ("fixed", "camera", "trace"):
            for mode in MODES:
                with patch.object(
                    Path,
                    "is_file",
                    return_value=True
                ):
                    lines = settings(
                        Path("/tmp/h510-test"),
                        mode,
                        suite
                    ).splitlines()
                expected = 1 if mode == "h58" else 2
                self.assertIn(
                    f"    detector_cuda: {expected}",
                    lines
                )
                affine = [line.strip() for line in lines if "pose_affine_cuda" in line]
                self.assertEqual(
                    affine,
                    [] if mode == "h58" else [f"pose_affine_cuda: {int(mode == 'h59')}"]
                )
                frames = {"trace": 120, "camera": 960, "fixed": 360}
                self.assertIn(
                    f"max_frames: {frames[suite]}",
                    lines
                )
