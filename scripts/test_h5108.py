"""H5.10.8 测试 USB 事件筛选、时间窗和回放相对时间隔离。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from analyze_h5108 import analyze, disconnects


class TestIsolation(unittest.TestCase):
    def test_interface_filter(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "usb.csv"
            path.write_text(
                "time,action,device\n1,unbind,1-3.3\n2,remove,1-4\n"
                "3,unbind,1-4:1.0\n4,bind,1-4:1.0\n"
            )
            self.assertEqual(
                disconnects(path),
                [3.0]
            )

    def test_window(self):
        rows = [
            {"completed_s": i, "frame": i, "interval_ms": 51 if i == 2 else 50}
            for i in (1, 2, 3)
        ]
        samples = [
            {"time": t, "gap_ms": 5, "wait_ns": t * 1e6}
            for t in (1.9, 2, 2.1)
        ]
        with patch("analyze_h5108.frames", return_value=rows), patch("analyze_h5108.read_csv", return_value=samples):
            for suite in ("camera", "fixed"):
                report = analyze(
                    Path("."),
                    suite,
                    [1, 2, 3]
                )
                self.assertEqual(
                    report["over50"],
                    [2]
                )
                if suite == "fixed":
                    self.assertFalse(report["windows"])
                else:
                    self.assertEqual(
                        len(report["windows"]),
                        1
                    )
                    self.assertAlmostEqual(
                        report["windows"][0]["main_wait_ms"],
                        0.2
                    )
