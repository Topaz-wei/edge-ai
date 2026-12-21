"""验证 H5.10.5 缓冲对照、V4L2 帧序号回绕、解码顺序与帧龄计算。"""
import unittest
from pathlib import Path

from analyze_h5105 import probe_timing, live_timing
from analyze_h553 import POST
from benchmark_h5105 import BUFFERS, configuration


class CameraTimingTest(unittest.TestCase):
    def test_configuration(self):
        baseline = None
        for buffers in BUFFERS:
            lines = configuration(
                Path("/tmp/h5105"),
                buffers
            ).splitlines()
            lines.remove(f"capture_buffers: {buffers}")
            if baseline is None:
                baseline = lines
            self.assertEqual(
                lines,
                baseline
            )
            self.assertIn(
                "    detector_cuda: 1",
                lines
            )

    def test_direct_modes(self):
        previous = dict(sequence=2**32 - 1, timestamp=7, dequeued=40)
        row = dict(
            timestamp=40, start=50, ready=73, dequeued=74, copied=0, decoded=82,
            queued=83, flags=0x2000, bytes=40000, sequence=0
        )
        result = probe_timing(
            row,
            previous,
            "decode"
        )
        self.assertEqual(
            [result[k] for k in ("sequence_step", "poll_ms", "dq_age_ms", "decode_ms", "decoded_age_ms")],
            [1, 23, 34, 8, 42]
        )
        with self.assertRaises(ValueError):
            probe_timing(
                row,
                previous,
                "copy"
            )
        row.update(copied=75, queued=76, decoded=84, sequence=1)
        result = probe_timing(
            row,
            previous,
            "copy"
        )
        self.assertEqual(
            [result[k] for k in ("sequence_step", "hold_ms", "decode_ms", "copy_ms")],
            [2, 2, 8, 1]
        )
        row.update(copied=0, decoded=0, flags=0)
        with self.assertRaises(ValueError):
            probe_timing(
                row,
                previous,
                "raw"
            )

    def test_live_age(self):
        previous = dict.fromkeys(POST, 0)
        previous.update(frame=60, end_ms=100, progress_logged=0, capture_timestamp_ms=10)
        row = dict(
            end_ms=133, capture_timestamp_ms=43, read_age_ms=41, completion_age_ms=58,
            grab_ms=22, retrieve_ms=8, prepare_ms=3, queue_wait_ms=1, geometry_ms=0,
            pipeline_ms=13, acquire_ms=20, scene_hand_count=1
        )
        timing = live_timing(
            row,
            previous
        )
        self.assertEqual(
            [timing["grab_age_est_ms"], timing["post_read_ms"]],
            [33, 17]
        )
