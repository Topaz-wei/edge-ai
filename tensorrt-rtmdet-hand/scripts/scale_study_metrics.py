# 对完整 NCHW 参考值执行孤立 signed INT8 QDQ；FP64 累加，返回全局与逐通道指标。
import numpy as np


def summarize(values, count):
    absolute, squared, reference, quantized, dot, outside, maximum = values
    return {
        'mae': float(absolute / count),
        'rmse': float(np.sqrt(squared / count)),
        'max_abs': float(maximum),
        'relative_l2': float(np.sqrt(squared / reference)) if reference else None,
        'cosine': float(dot / np.sqrt(reference * quantized)) if reference and quantized else None,
        'sqnr_db': float(10 * np.log10(reference / squared)) if reference and squared else None,
        'sqnr_status': 'finite' if reference and squared else ('zero_signal' if not reference else 'infinite_exact'),
        'outside_grid_fraction': float(outside / count),
        'squared_error': float(squared),
    }


def evaluate(data, ranges):
    ranges = np.asarray(ranges, dtype=np.float64)
    if data.ndim != 4 or ranges.shape != (data.shape[1],):
        raise ValueError('Expected NCHW and one R per channel')
    if not np.isfinite(ranges).all() or (ranges < 0).any():
        raise ValueError('Invalid range')
    scale = np.where(ranges > 0, ranges / 127, 1.)[:, None, None]
    sums = np.zeros((7, data.shape[1]), dtype=np.float64)
    for image in data:
        x = image.astype(np.float64)
        if not np.isfinite(x).all():
            raise ValueError('Nonfinite activation')
        if np.any(x[ranges == 0] != 0):
            raise ValueError('Zero range requires a zero channel')
        y = np.rint(np.clip(x / scale, -128, 127)) * scale
        error = y - x
        sums[0] += np.abs(error).sum(axis=(1, 2))
        sums[1] += np.square(error).sum(axis=(1, 2))
        sums[2] += np.square(x).sum(axis=(1, 2))
        sums[3] += np.square(y).sum(axis=(1, 2))
        sums[4] += (x * y).sum(axis=(1, 2))
        sums[5] += ((x < -128 * scale) | (x > 127 * scale)).sum(axis=(1, 2))
        sums[6] = np.maximum(sums[6], np.abs(error).max(axis=(1, 2)))
    totals = sums.sum(axis=1)
    totals[6] = sums[6].max()
    result = summarize(totals, data.size)
    channel_count = data.shape[0] * data.shape[2] * data.shape[3]
    result['channels'] = [summarize(sums[:, c], channel_count) for c in range(data.shape[1])]
    return result


def choose_channels(ranges, metrics):
    # 选择只接收 calibration 结果；调用方不得传入 development 指标。
    errors = np.array([[c['squared_error'] for c in row['channels']] for row in metrics])
    indices = np.argmin(errors, axis=0)
    return np.array([ranges[i][c] for c, i in enumerate(indices)])
