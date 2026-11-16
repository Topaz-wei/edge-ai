# 验证检测后处理的空输出、阈值边界、NMS与坐标还原。
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from detector_reference import postprocess


class ReferenceTests(unittest.TestCase):
    def test_empty(self):
        result = postprocess(np.zeros((2, 4)), np.zeros(2), 1.0)
        self.assertEqual(result.shape, (0, 5))

    def test_threshold_and_scale(self):
        boxes = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=np.float32)
        scores = np.array([0.3, 0.31], dtype=np.float32)
        result = postprocess(boxes, scores, 0.5)
        self.assertEqual(len(result), 1)
        np.testing.assert_array_equal(result[0, :4], [40, 40, 60, 60])

    def test_suppression(self):
        boxes = np.array([[0, 0, 10, 10], [0, 0, 10, 10], [20, 20, 30, 30]], dtype=np.float32)
        result = postprocess(boxes, np.array([0.9, 0.8, 0.7]), 1.0)
        self.assertEqual(len(result), 2)
        np.testing.assert_allclose(result[:, 4], [0.9, 0.7])


if __name__ == '__main__':
    unittest.main()
