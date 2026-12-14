# cache范围只作为参考激活的外部包络；与真实TensorRT截断率严格区分。
import struct
import numpy as np


def decode_scale(hex_value):
    scale = struct.unpack('!f', bytes.fromhex(hex_value))[0]
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Expected finite positive cache scale')
    return scale


def range_counts(values, scale):
    a = np.asarray(values, dtype=np.float64)
    if not np.isfinite(a).all() or not np.isfinite(scale) or scale <= 0:
        raise ValueError('Invalid range inputs')
    return {'elements': a.size, 'outside_symmetric': int(np.count_nonzero(np.abs(a) > 127*scale)),
            'outside_grid': int(np.count_nonzero((a < -128*scale) | (a > 127*scale)))}
