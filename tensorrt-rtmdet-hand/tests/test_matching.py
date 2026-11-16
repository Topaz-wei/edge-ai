# 检测一致性匹配测试：重排不应被误报，重复框只能匹配一次，远离框必须保留为缺失/额外。
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from validate_stages import match, read_cpp
import tempfile


class MatchingTests(unittest.TestCase):
    def test_nonfinite_cpp_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'detections.csv'
            path.write_text('nan,0,1,1,0.5\n')
            with self.assertRaises(ValueError):
                read_cpp(path)

    def test_reorder(self):
        reference = np.array([[0, 0, 10, 10, .9], [20, 20, 30, 30, .8]])
        result = match(reference, reference[::-1], 100)
        self.assertEqual(result['missing'], 0)
        self.assertEqual(result['extra'], 0)
        self.assertTrue(all(row['iou'] == 1 for row in result['matched']))

    def test_duplicate(self):
        reference = np.array([[0, 0, 10, 10, .9]])
        result = match(reference, np.repeat(reference, 2, axis=0), 100)
        self.assertEqual(result['missing'], 0)
        self.assertEqual(result['extra'], 1)

    def test_empty_and_disjoint(self):
        reference = np.array([[0, 0, 10, 10, .9]])
        result = match(reference, np.empty((0, 5)), 100)
        self.assertEqual(result['missing'], 1)
        result = match(reference, np.array([[40, 40, 50, 50, .8]]), 100)
        self.assertEqual((result['missing'], result['extra']), (1, 1))


if __name__ == '__main__':
    unittest.main()
