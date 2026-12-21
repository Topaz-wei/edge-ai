"""检查 H5.10.6 分组控制、辅助流归属与重叠计算。"""
from pathlib import Path
import unittest
from unittest.mock import patch

from analyze_h5106 import device, tag_frequency
from benchmark_h5106 import MODES, ORDER, configuration


class CompetitionTest(unittest.TestCase):
    def test_factorial(self):
        self.assertEqual(
            set(MODES.values()),
            {(0, 0), (0, 1), (1, 0), (1, 1)}
        )
        for suite, order in ORDER.items():
            reference = None
            for slot in order:
                mode = list(MODES)[slot]
                parallel, graph = MODES[mode]
                with patch.object(
                    Path,
                    "is_file",
                    return_value=True
                ):
                    lines = configuration(
                        Path("/tmp/h5106"),
                        mode,
                        suite
                    ).splitlines()
                lines.remove(f"    parallel: {parallel}")
                lines.remove(f"    detector_graph: {graph}")
                for field in ("graph: 1", "pose_graph: 0", "detector_cuda: 1", "pose_cuda: 1"):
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

    def test_frequency_brackets(self):
        rows = [
            dict(capture_timestamp_ms=stamp, completion_age_ms=20, pipeline_ms=15)
            for stamp in (0, 50, 100, 200)
        ]
        samples = [
            dict(monotonic_s=stamp, hz=hz)
            for stamp, hz in ((0, 510000000), (0.05, 510000000), (0.10, 612000000), (0.2, 612000000))
        ]
        tag_frequency(
            rows,
            samples
        )
        self.assertEqual(
            [row["sampled_mhz"] for row in rows],
            [510, None, None, None]
        )

    def test_kernel_windows(self):
        frame = {"hand": (0, 25, 1), "finish": (5, 12, 1), "yolo": (0, 21, 2)}
        kernels = [
            (0, 1, 1, "resizeBgr", None),
            (1, 2, 2, "sumPixels", None),
            (1, 5, 1, "det", None),
            (3, 7, 3, "aux", None),
            (4, 19, 2, "infer", 1),
            (9, 10, 1, "det", None),
            (13, 20, 1, "sample", None)
        ]
        result = device(
            kernels,
            frame,
            False,
            {}
        )
        self.assertEqual(
            [result[k] for k in ("det_aux_count", "det_busy", "det_gaps", "det_overlap", "pose_overlap")],
            [1, 7, 2, 5, 6]
        )
        with self.assertRaises(ValueError):
            device(
                kernels,
                frame,
                True,
                {}
            )
