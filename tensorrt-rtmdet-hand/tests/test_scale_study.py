# 验证离线量化的舍入、饱和、通道及零范数边界。
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from scale_study_metrics import evaluate, choose_channels

class ScaleStudyTest(unittest.TestCase):
    def test_signed_grid_and_ties(self):
        x = np.array([-129., -128., -.5, .5, 1.5, 127., 128.]).reshape(1, 1, 1, 7)
        result = evaluate(x, np.array([127.]))
        expected = np.array([-128., -128., 0., 0., 2., 127., 127.])
        self.assertAlmostEqual(result['mae'], np.abs(expected - x.ravel()).mean())
        self.assertAlmostEqual(result['outside_grid_fraction'], 2 / 7)
        self.assertAlmostEqual(result['rmse'], np.sqrt(np.mean((expected - x.ravel()) ** 2)))

    def test_zero_channel(self):
        result = evaluate(np.zeros((2, 2, 3, 3)), np.array([0., 1.]))
        self.assertEqual(result['mae'], 0)
        self.assertIsNone(result['relative_l2'])
        self.assertIsNone(result['sqnr_db'])
        self.assertIsNone(result['cosine'])

    def test_channel_selection_and_metrics(self):
        x = np.array([.1, .3, 10., 30.]).reshape(1, 2, 1, 2)
        ranges = [np.array([1., 1.]), np.array([32., 32.])]
        rows = [evaluate(x, r) for r in ranges]
        selected = choose_channels(ranges, rows)
        np.testing.assert_array_equal(selected, [1., 32.])
        oracle = evaluate(x, selected)
        self.assertLessEqual(oracle['rmse'], min(row['rmse'] for row in rows))
        self.assertEqual(len(oracle['channels']), 2)

    def test_reject_nonfinite(self):
        with self.assertRaises(ValueError):
            evaluate(np.array([np.nan]).reshape(1, 1, 1, 1), np.array([1.]))

if __name__ == '__main__':
    unittest.main()
