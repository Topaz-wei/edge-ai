# 分支诊断回归：阈值边界、空前景和坐标平移不能互相掩盖。
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from branch_metrics import score_statistics, bbox_statistics


class BranchTests(unittest.TestCase):
    def test_score_threshold(self):
        result = score_statistics(np.array([0, 0.05, 0.1, 0.2, 0.3, 0.9], dtype=np.float32))
        self.assertEqual(result['above']['0.3'], 1)
        self.assertEqual(result['above']['0.05'], 4)
        self.assertAlmostEqual(result['maximum'], 0.9, places=6)

    def test_histogram_preserves_out_of_range_values(self):
        result = score_statistics(np.array([-5.96e-8, 0, 0.5, 1, 1.000001]))
        hist = result['histogram']
        self.assertEqual(hist['underflow_count'], 1)
        self.assertEqual(hist['overflow_count'], 1)
        self.assertEqual(sum(hist['counts']), 3)
        self.assertEqual(result['maximum'], 1.000001)

    def test_translation(self):
        reference = np.array([[0, 0, 10, 20]], dtype=float)
        actual = reference + [3, 4, 3, 4]
        result = bbox_statistics(reference, actual, 0.5)
        self.assertEqual(result['center_input_px']['mean'], 5)
        self.assertEqual(result['center_source_px']['mean'], 10)
        self.assertEqual(result['width_delta_input_px']['mae'], 0)
        self.assertEqual(result['height_delta_input_px']['mae'], 0)

    def test_empty_and_nonfinite(self):
        result = bbox_statistics(np.empty((0, 4)), np.empty((0, 4)), 1)
        self.assertEqual(result, {'count': 0})
        with self.assertRaises(ValueError):
            score_statistics(np.array([np.nan]))


if __name__ == '__main__':
    unittest.main()
