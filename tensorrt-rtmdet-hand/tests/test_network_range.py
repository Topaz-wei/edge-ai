# 验证直方图筛选只作近似，精确目标与独立开发集不混用。
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from network_range_metrics import histogram_metrics, quantile, profile

class NetworkRangeTest(unittest.TestCase):
    def test_exact_singletons(self):
        x = np.array([-2., -1., 0., 1., 2.])
        histogram = {'counts': np.ones(5), 'sum': x, 'square_sum': x*x, 'centers': x}
        result = histogram_metrics(histogram, 127.)
        self.assertAlmostEqual(result['squared_error'], 0.)
        self.assertAlmostEqual(result['relative_l2'], 0.)

    def test_clipping(self):
        x = np.array([-129., 128.])
        histogram = {'counts': np.ones(2), 'sum': x, 'square_sum': x*x, 'centers': x}
        result = histogram_metrics(histogram, 127.)
        self.assertAlmostEqual(result['squared_error'], 2.)
        self.assertAlmostEqual(result['outside_grid_fraction'], 1.)

    def test_quantile_interpolation(self):
        self.assertAlmostEqual(quantile(np.array([5, 5]), np.array([0., 1., 2.]), 50), 1.)

    def test_streaming_moments_and_channel_coverage(self):
        values = np.array([-129., -128., 0., 1., 127., 128., 3., 5.]).reshape(2, 2, 1, 2)
        statistics, histogram = profile(
            values,
            1.
        )
        self.assertEqual(int(histogram['counts'].sum()), values.size)
        self.assertAlmostEqual(histogram['sum'].sum(), values.sum())
        self.assertAlmostEqual(histogram['square_sum'].sum(), np.square(values).sum())
        np.testing.assert_array_equal(
            statistics['channel_entropy_outside_fraction'],
            [0.5, 0.]
        )

class MappingTest(unittest.TestCase):
    def test_concat_slice_is_not_logical_alias(self):
        from network_range_inventory import safe_reformat_alias
        shapes = {'743': [1, 16, 80, 80], '744': [1, 32, 80, 80]}
        self.assertFalse(safe_reformat_alias({'Name': '743', 'Dimensions': [1,16,80,80]}, {'Name': '744', 'Dimensions': [1,16,80,80]}, shapes))
        self.assertFalse(safe_reformat_alias({'Name': 'generated', 'Dimensions': [1,16,80,80]}, {'Name': '744', 'Dimensions': [1,16,80,80]}, shapes))

    def test_whole_input_reformat_is_supported(self):
        from network_range_inventory import safe_reformat_alias
        self.assertTrue(safe_reformat_alias({'Name': 'input', 'Dimensions': [1,3,320,320]}, {'Name': 'generated', 'Dimensions': [1,3,320,320]}, {'input': [1,3,320,320]}))


if __name__ == '__main__':
    unittest.main()
