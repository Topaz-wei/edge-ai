# 验证cache数值解析和对称包络/有符号INT8网格的区别。
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from range_metrics import decode_scale, range_counts


class RangeTests(unittest.TestCase):
    def test_scale(self):
        self.assertEqual(decode_scale('3f800000'), 1.)
        for value in ['00000000','7f800000','bf800000']:
            with self.assertRaises(ValueError):
                decode_scale(value)

    def test_signed_boundaries(self):
        r=range_counts(np.array([-129.,-128.,-127.,0.,127.,128.]), 1.)
        self.assertEqual(r['outside_symmetric'],3)
        self.assertEqual(r['outside_grid'],2)
        self.assertEqual(r['elements'],6)

    def test_nonfinite(self):
        with self.assertRaises(ValueError):
            range_counts(np.array([np.nan]),1.)

class DistributionTests(unittest.TestCase):
    def test_exact_quantiles_channels_and_histograms(self):
        from analyze_range_activations import statistics
        a=np.array([[[[-129.,0.]],[[1.,128.]]],[[[-128.,2.]],[[3.,127.]]]],dtype=np.float32)
        r=statistics(a,1.,np.linspace(-130,130,27),np.linspace(0,130,14))
        self.assertEqual(r['channel_min'],[-129.,1.])
        self.assertEqual(r['channel_max'],[2.,128.])
        self.assertEqual(r['reference_outside_grid_fraction'],2/8)
        self.assertEqual(r['per_channel_outside_grid_fraction'],[1/4,1/4])
        self.assertEqual(sum(r['signed_histogram']['counts']),8)
        self.assertEqual(sum(r['absolute_histogram']['counts']),8)
        self.assertEqual(r['percentiles']['50'],float(np.percentile(a,50)))
        self.assertAlmostEqual(r['mean'],float(a.astype(float).mean()))
        self.assertAlmostEqual(r['std'],float(a.astype(float).std()))
