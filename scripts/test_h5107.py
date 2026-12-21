"""验证长测窗口边界、尾部阈值和帧龄变化分解。"""
import unittest

from analyze_h5107 import FIELDS, enrich, segment, statistics
from analyze_h553 import POST


class LongRunTests(unittest.TestCase):
    def test_interval_boundary(self):
        previous = dict.fromkeys(POST, 0)
        previous.update({
            "end_ms": 100,
            "progress_logged": 0,
            "frame": 60,
            "completion_age_ms": 60,
            "capture_timestamp_ms": 1000
        })
        row = {
            "end_ms": 156,
            "acquire_ms": 38,
            "pipeline_ms": 18,
            "capture_timestamp_ms": 1066,
            "read_age_ms": 31,
            "completion_age_ms": 50
        }
        enrich(
            previous,
            row
        )
        self.assertEqual(
            row["interval_ms"],
            row["capture_gap_ms"] + row["age_change_ms"]
        )
        self.assertEqual(
            row["age_change_ms"],
            -10
        )

    def test_telemetry_and_thresholds(self):
        row = dict.fromkeys(FIELDS, 0)
        row.update({
            "completed_s": 1,
            "interval_ms": 50,
            "completion_age_ms": 101,
            "scene_yolo_last": 1,
            "scene_hand_count": 0
        })
        sample = dict.fromkeys(("gpu_pct", "mhz", "temp_c", "gpu_soc_w", "rss_mib"), 0)
        samples = [dict(sample, time=t) for t in (0.95, 1, 1.2)]
        report = segment(
            [row],
            samples
        )
        self.assertEqual(
            report["mhz"]["n"],
            1
        )
        self.assertEqual(
            report["interval_ms_over50"],
            0
        )
        self.assertEqual(
            report["completion_age_ms_over100"],
            1
        )

    def test_extreme_percentile(self):
        self.assertAlmostEqual(
            statistics(range(1001))["p999"],
            999
        )
