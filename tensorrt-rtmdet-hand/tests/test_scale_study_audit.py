# 确保发布离线研究前，旧 activation 的 capture 身份不能与重建后的来源锁混用。
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from scale_study_audit import validate_capture_links

class CaptureIdentityTest(unittest.TestCase):
    def test_accept_matching_locks(self):
        validate_capture_links('same', [{'input_lock_sha256': 'same'}])

    def test_reject_rebuilt_source_lock(self):
        with self.assertRaises(ValueError):
            validate_capture_links('new', [{'input_lock_sha256': 'old'}])

if __name__ == '__main__':
    unittest.main()
