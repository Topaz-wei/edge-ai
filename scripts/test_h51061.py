"""验证固定频率测试的恢复路径、交叉顺序和异常采样拒绝逻辑。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from analyze_h51061 import adjusted, window
from benchmark_h51061 import schedule
from h51061_clocks import TARGETS, limits, session


class ClockTests(unittest.TestCase):
    def test_restore_on_error(self):
        with TemporaryDirectory() as folder:
            device = Path(folder)
            (device / "min_freq").write_text("306000000")
            (device / "max_freq").write_text("930750000")
            (device / "available_frequencies").write_text("510000000 714000000 930750000")
            original = limits(device)
            with self.assertRaises(ValueError):
                with session(device) as change:
                    for hz in TARGETS + TARGETS[::-1]:
                        change(hz)
                        self.assertEqual(
                            limits(device),
                            (hz, hz)
                        )
                    change(42)
            self.assertEqual(
                limits(device),
                original
            )

    def test_order(self):
        for hz in TARGETS:
            modes = [mode for target, mode in schedule(True) if hz == target]
            self.assertEqual(
                sorted(modes),
                ["parallel"] * 2 + ["parallelgraph"] * 2
            )
            self.assertEqual(
                modes,
                modes[::-1]
            )

    def test_telemetry(self):
        rows = [{"interval_ms": 2000}]
        samples = [{"time": i / 10, "hz": TARGETS[0]} for i in range(20)]
        self.assertTrue(window(
            samples,
            rows,
            2,
            TARGETS[0]
        ))
        samples[8]["hz"] = TARGETS[1]
        with self.assertRaises(ValueError):
            window(
                samples,
                rows,
                2,
                TARGETS[0]
            )
        with self.assertRaises(ValueError):
            window(
                samples[:10],
                rows,
                2,
                0
            )

    def test_adjusted(self):
        left = {
            0: {"age_ms": {"n": 25, "mean": 50}},
            1: {"age_ms": {"n": 5, "mean": 56}},
            2: {"age_ms": {"n": 1, "mean": 90}}
        }
        right = {
            0: {"age_ms": {"n": 10, "mean": 49}},
            1: {"age_ms": {"n": 20, "mean": 58}}
        }
        result = adjusted(
            left,
            right
        )
        self.assertEqual(
            result["age_ms"],
            [52, 52]
        )
