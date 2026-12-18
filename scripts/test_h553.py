"""验证跨帧日志归因和分支完成顺序与实际等待的区别。"""
import unittest

from analyze_h553 import branch, interval


class CriticalPathTest(unittest.TestCase):
    def test_previous_flush(self):
        previous = {
            "frame": 90, "end_ms": 100, "progress_logged": 1, "bookkeeping_ms": 1,
            "progress_write_ms": 2, "progress_flush_ms": 1000, "release_ms": 3
        }
        current = {
            "end_ms": 1120, "acquire_ms": 1, "pipeline_ms": 12, "queue_wait_ms": 999,
            "progress_flush_ms": 0
        }
        result = interval(
            previous,
            current
        )
        self.assertEqual(
            result["previous_progress_flush_ms"],
            1000
        )
        self.assertEqual(
            result["unattributed_ms"],
            1
        )
        current["end_ms"] = 1100
        with self.assertRaises(ValueError):
            interval(
                previous,
                current
            )

    def test_branch_order_is_not_wait(self):
        rows = []
        for yolo, hand, pending, wait in [(11, 10, 0, 0), (9, 10, 0, 0), (14, 10, 1, 4)]:
            rows.append({
                "scene_yolo_end_ms": yolo,
                "scene_hand_end_ms": hand,
                "scene_branch_gap_ms": abs(yolo - hand),
                "scene_join_pending": pending,
                "scene_join_wait_ms": wait,
                "pipeline_ms": 15,
            })
        result = branch(rows)
        self.assertEqual(
            result["last"],
            {"yolo": 2, "hand": 1}
        )
        self.assertEqual(
            result["pending"],
            1
        )
        self.assertEqual(
            result["wait_when_pending"]["mean"],
            4
        )


if __name__ == "__main__":
    unittest.main()
