"""验证 H5.10.2 各方案的独立开关、采样顺序和回退保护。"""
import unittest
from pathlib import Path
from unittest.mock import patch

from benchmark_h5102 import MODES, configuration, isolated, startup


class FixedBatchTest(unittest.TestCase):
    def test_modes(self):
        for mode in MODES:
            with patch.object(
                Path,
                "is_file",
                return_value=True
            ):
                lines = configuration(
                    Path("/tmp/h5102-test"),
                    mode,
                    "fixed"
                ).splitlines()
            for key, value in {
                "parallel": int(mode != "serial"),
                "pose_fixed_batches": int(mode != "dynamic"),
                "detector_cuda": 1,
                "pose_graph": 0,
                "detector_graph": 0,
                "graph": 1
            }.items():
                self.assertEqual(
                    [line.strip() for line in lines if line.strip().startswith(key + ":")],
                    [f"{key}: {value}"]
                )

    def test_isolated(self):
        rows = [
            {"batch": batch, "changed": changed}
            for _ in range(320)
            for batch in (1, 2)
            for changed in (1, 0)
        ]
        self.assertEqual(
            len(isolated(rows)),
            1200
        )
        rows[-1]["changed"] = 1
        with self.assertRaises(ValueError):
            isolated(rows)

    def test_reject_fallback(self):
        log = """Pose runners=1 init_ms=100.1 io_bytes=100 free_delta=-100
Hand graphs detector=0 pose_batches=0
Detector CUDA mode=1
Pose processing CUDA"""
        with patch.object(
            Path,
            "read_text",
            return_value=log
        ):
            prefix = Path("/tmp/h5102-test")
            startup(
                prefix,
                "dynamic"
            )
            with self.assertRaises(ValueError):
                startup(
                    prefix,
                    "fixed"
                )
