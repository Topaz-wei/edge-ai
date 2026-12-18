"""检查 H5.8/H5.9 对照组只切换检测路径，并覆盖实时和回放统计。"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import benchmark_h59 as bench


class HandsBenchmarkTest(unittest.TestCase):
    def test_modes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for live in (False, True):
                for mode in range(3):
                    with patch.object(
                        Path,
                        "is_file",
                        return_value=True
                    ):
                        text = bench.config(
                            root / "case",
                            mode,
                            live
                        )
                    for key, value in {
                        "detector_cuda": mode,
                        "detector_graph": 0,
                        "pose_graph": 0,
                        "graph": 1,
                        "parallel": 1,
                        "pose_cuda": 1,
                        "progress_log": 0,
                        "display": 0,
                        "max_frames": 960 if live else 360,
                        "input_stage": "camera" if live else "business"
                    }.items():
                        actual = [
                            line.strip() for line in text.splitlines()
                            if line.strip().startswith(key + ":")
                        ]
                        self.assertEqual(
                            actual,
                            [f"{key}: {value}"]
                        )
                    self.assertEqual(
                        "capture_width" in text,
                        live
                    )

    def test_intervals(self):
        rows = [{
            "pipeline_ms": 10,
            "scene_rtmdet_ms": 4,
            "prepare_ms": 2,
            "scene_shared_upload_ms": 0.1,
            "interval_ms": value,
            "completion_age_ms": -1,
            "scene_yolo_last": 1
        } for value in (50, 100, 150)]
        report = bench.stats(rows)
        self.assertEqual(
            [report[k] for k in ("fps", "over50", "over100", "yolo_last")],
            [10, 2, 1, 3]
        )
        self.assertEqual(
            report["age_ms"],
            {"n": 0}
        )
