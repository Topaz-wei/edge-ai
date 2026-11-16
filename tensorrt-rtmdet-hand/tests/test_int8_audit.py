# 校准输入失败路径测试：拒绝非有限值、损坏文件及错误尺寸，不依赖GPU。
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from audit_int8 import validate_tensor
from detector_reference import digest


class AuditTests(unittest.TestCase):
    def test_invalid_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'input.bin'
            values = np.zeros(3 * 320 * 320, dtype=np.float32)
            values.tofile(path)
            validate_tensor(path, digest(path))
            with self.assertRaises(ValueError):
                validate_tensor(path, '0' * 64)
            values[10] = np.nan
            values.tofile(path)
            with self.assertRaises(ValueError):
                validate_tensor(path, digest(path))
            path.write_bytes(b'1234')
            with self.assertRaises(ValueError):
                validate_tensor(path, digest(path))


if __name__ == '__main__':
    unittest.main()
