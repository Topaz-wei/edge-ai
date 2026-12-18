"""检查 H5.4 预热边界、相邻完成间隔、分批与双检测配置。"""
import csv
import tempfile
import unittest
from pathlib import Path

from analyze_h54 import aggregate, read_run
from benchmark_h54 import config


class H54Test(unittest.TestCase):
    def test_cpu_detector_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            for group in ("B", "C", "D"):
                path = config(
                    Path(tmp),
                    "camera",
                    group,
                    group
                )
                self.assertNotIn(
                    "detector_cuda: 1",
                    path.read_text()
                )

    def test_detector_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            yaml = config(
                Path(tmp),
                "fixed",
                "B",
                "fixed-1-B"
            ).read_text()
            self.assertIn(
                "type: person_hand_boxes",
                yaml
            )
            self.assertNotIn(
                "pose:",
                yaml
            )
            self.assertNotIn(
                "capture_",
                yaml
            )

    def test_warmup_and_pose(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.csv"
            path.with_suffix(".log").write_text(
                "Capture FOURCC: FFV1\nActual capture: 360x640\nSource FPS: 30; writer FPS: 30\nFrames: 3\n"
            )
            path.with_suffix(".stats").write_text("CPU [10%@1000,30%@1000] EMC_FREQ 0% GR3D_FREQ 60%\n")
            fields = (
                "frame,end_ms,read_ms,grab_ms,retrieve_ms,draw_ms,display_ms,encode_ms,"
                "geometry_ms,prepare_ms,pipeline_ms,completion_age_ms,scene_hand_count,"
                "scene_pose_batches,scene_rtmpose_ms,scene_roi_prepare_ms"
            )
            with path.open("w") as stream:
                writer = csv.writer(stream)
                writer.writerow(fields.split(","))
                for i, end, hands in [(1, 900, 1), (2, 910, 0), (3, 940, 2)]:
                    batches = int(hands > 0)
                    writer.writerow([
                        i, end, 0, 0, 0, 0, 0, 0, 0, 2, 7, -1, hands, batches, batches * 3, batches
                    ])
            meta = {"frames": 3, "warmup": 1}
            rows, stats = read_run(
                path,
                meta,
                "C",
                "fixed"
            )
            result = aggregate(
                rows,
                stats
            )
            self.assertEqual(
                result["fps"],
                50
            )
            self.assertEqual(
                result["hand_histogram"],
                {0: 1, 2: 1}
            )
            self.assertNotIn(
                "completion_age_ms",
                result["metrics"]
            )
            with self.assertRaises(ValueError):
                read_run(
                    path,
                    meta,
                    "B",
                    "fixed"
                )


if __name__ == "__main__":
    unittest.main()
