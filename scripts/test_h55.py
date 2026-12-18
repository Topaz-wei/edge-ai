"""验证 GPU 时间交集不重复计算辅助流，不把内核间隙算作执行时间。"""
import unittest

from analyze_h55 import duration, overlap


class KernelIntervals(unittest.TestCase):
    def test_auxiliary_stream(self):
        primary = [(10, 18), (5, 8), (12, 19)]
        other = [(7, 11), (13, 16)]
        self.assertEqual(
            duration(primary),
            12
        )
        shared = overlap(
            primary,
            other
        )
        self.assertEqual(
            shared,
            5
        )

    def test_gaps(self):
        shared = overlap(
            [(1, 5), (10, 13)],
            [(5, 10)]
        )
        self.assertEqual(
            shared,
            0
        )
        with self.assertRaises(ValueError):
            duration([(2, 1)])


if __name__ == "__main__":
    unittest.main()
