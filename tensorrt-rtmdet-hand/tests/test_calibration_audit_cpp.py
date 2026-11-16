# 使用独立C++ CPU审计入口拒绝重复输入与伪造哈希，不初始化校准GPU缓冲。
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT.parent / 'build-shared/tensorrt-rtmdet-hand/rtmdet_int8'
AUDIT = ROOT / 'validation/h3-int8/audit.json'


@unittest.skipUnless(BINARY.exists() and AUDIT.exists(), 'Requires local H3 audit and C++ executable')
class CppAuditTests(unittest.TestCase):
    def check_rejected(self, data):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'bad-audit.json'
            path.write_text(json.dumps(data))
            result = subprocess.run(
                [str(BINARY), 'audit', str(path), str(ROOT / 'configs/rtmdet_hand_int8.json'),
                 str(Path(directory) / 'unused.engine'), str(Path(directory) / 'unused.cache')],
                capture_output=True,
                text=True
            )
            self.assertNotEqual(result.returncode, 0)

    def test_duplicate(self):
        data = json.loads(AUDIT.read_text())
        data['samples'][1] = data['samples'][0]
        self.check_rejected(data)

    def test_hash_mismatch(self):
        data = json.loads(AUDIT.read_text())
        data['samples'][0]['sha256'] = '0' * 64
        self.check_rejected(data)


if __name__ == '__main__':
    unittest.main()
