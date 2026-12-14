# 验证Activation度量的缩放、零范数、非有限与形状约束。
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from activation_metrics import metrics


class ActivationTests(unittest.TestCase):
    def test_identity_and_scaling(self):
        x = np.array([1., -2., 3.])
        same = metrics(x, x)
        self.assertEqual(same['mae'], 0)
        self.assertAlmostEqual(same['cosine'], 1)
        scaled = metrics(x, 2*x)
        self.assertAlmostEqual(scaled['relative_l2'], 1)
        self.assertAlmostEqual(scaled['cosine'], 1)
        self.assertAlmostEqual(scaled['actual_mean'], 2*x.mean())
        self.assertAlmostEqual(scaled['actual_std'], 2*x.std())

    def test_zero_and_nonfinite(self):
        z = metrics(np.zeros(3), np.ones(3))
        self.assertIsNone(z['cosine'])
        self.assertIsNone(z['relative_l2'])
        bad = metrics(np.ones(1), np.array([np.nan]))
        self.assertEqual(bad['actual_nonfinite'], 1)
        self.assertIsNone(bad['mae'])

    def test_shape_and_empty(self):
        for a, b in [(np.ones(2), np.ones(3)), (np.array([]), np.array([]))]:
            with self.assertRaises(ValueError):
                metrics(a, b)

class ActivationReportTests(unittest.TestCase):
    def test_all_undefined_plot_value(self):
        from analyze_activation_probe import summarize, plot_value
        summary = summarize([None, None])
        self.assertTrue(np.isnan(plot_value(summary)))
        self.assertEqual(plot_value(summarize([0., 2.])), 1.)

class CaptureLogTests(unittest.TestCase):
    def test_existing_log_is_preserved(self):
        import tempfile
        from capture_activation_probe import run_cpp
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'build.log'
            path.write_text('original failure evidence')
            with self.assertRaises(FileExistsError):
                run_cpp([], path)
            self.assertEqual(path.read_text(), 'original failure evidence')
