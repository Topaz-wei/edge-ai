# 回归真实Inspector的Int8大小写，以及全漏检时不能误报高IoU或通过验收。
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from validate_int8 import layer_category, summarize


class ReportTests(unittest.TestCase):
    def test_actual_inspector_formats(self):
        self.assertEqual(layer_category(['Thirty-two wide channel vectorized row major Int8 format']), 'INT8')
        self.assertEqual(layer_category(['Row major Int8 format', 'Row major linear FP32']), 'FP32+INT8')
        self.assertEqual(layer_category(['Channel major FP16 format where channel % 8 == 0']), 'FP16')

    def test_all_missing(self):
        stats = summarize([{'reference_count': 2, 'actual_count': 0, 'missing': 2, 'extra': 0,
                            'matched': [], 'anchor_threshold_flips': 3}])
        self.assertEqual(stats['matched_hand_rate'], 0)
        self.assertEqual(stats['missing'], 2)
        self.assertIsNone(stats['min_iou'])
        self.assertIsNone(stats['max_center_px'])


if __name__ == '__main__':
    unittest.main()
