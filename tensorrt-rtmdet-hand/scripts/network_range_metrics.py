# 流式全元素统计与直方图候选筛选；最终 MSE 仍用完整数组精确复核。
import numpy as np

BINS = 65536


def quantile(counts, edges, percentage):
    cumulative = np.cumsum(counts)
    target = cumulative[-1] * percentage / 100
    index = min(int(np.searchsorted(cumulative, target)), len(counts) - 1)
    before = cumulative[index - 1] if index else 0
    fraction = (target - before) / counts[index] if counts[index] else 0
    return float(edges[index] + fraction * (edges[index + 1] - edges[index]))


def profile(data, entropy_scale):
    low, high = float(data.min()), float(data.max())
    if low == high:
        low, high = low - 1e-6, high + 1e-6
    edges = np.linspace(low, high, BINS + 1)
    absmax = max(abs(float(data.min())), abs(float(data.max())))
    abs_edges = np.linspace(0, max(absmax, 1e-12), BINS + 1)
    counts = np.zeros(BINS, dtype=np.int64)
    sums = np.zeros(BINS)
    squares = np.zeros(BINS)
    abs_counts = np.zeros(BINS, dtype=np.int64)
    channels = data.shape[1]
    channel_min, channel_max = np.full(channels, np.inf), np.full(channels, -np.inf)
    channel_sum, channel_square = np.zeros(channels), np.zeros(channels)
    channel_outside = np.zeros(channels, dtype=np.int64)
    for image in data:
        x = image.astype(np.float64)
        if not np.isfinite(x).all():
            raise ValueError('Nonfinite activation')
        channel_min = np.minimum(channel_min, x.min(axis=(1, 2)))
        channel_max = np.maximum(channel_max, x.max(axis=(1, 2)))
        channel_sum += x.sum(axis=(1, 2))
        channel_square += np.square(x).sum(axis=(1, 2))
        channel_outside += ((x < -128 * entropy_scale) | (x > 127 * entropy_scale)).sum(axis=(1, 2))
        flat = x.ravel()
        indices = np.clip(((flat - low) / (high - low) * BINS).astype(np.int64), 0, BINS - 1)
        counts += np.bincount(indices, minlength=BINS)
        sums += np.bincount(indices, weights=flat, minlength=BINS)
        squares += np.bincount(indices, weights=flat*flat, minlength=BINS)
        indices = np.minimum((np.abs(flat) / max(absmax, 1e-12) * BINS).astype(np.int64), BINS - 1)
        abs_counts += np.bincount(indices, minlength=BINS)
    centers = np.divide(sums, counts, out=(edges[:-1] + edges[1:]) / 2, where=counts > 0)
    n = data.shape[0] * data.shape[2] * data.shape[3]
    mean = float(channel_sum.sum() / data.size)
    stats = {'elements': int(data.size), 'samples': data.shape[0], 'min': float(channel_min.min()), 'max': float(channel_max.max()),
             'mean': mean, 'std': float(np.sqrt(max(0., channel_square.sum()/data.size - mean*mean))), 'absmax': absmax,
             'abs_percentiles_approx': {str(p): quantile(abs_counts, abs_edges, p) for p in [99, 99.9, 99.99, 99.999]},
             'signed_percentiles_approx': {str(p): quantile(counts, edges, p) for p in [99, 99.9, 99.99, 99.999]},
             'histogram_bin_width': float((high-low)/BINS), 'quantile_method': '65536-bin cumulative linear interpolation, approximate',
             'channel_min': channel_min.tolist(), 'channel_max': channel_max.tolist(),
             'channel_absmax': np.maximum(np.abs(channel_min), np.abs(channel_max)).tolist(),
             'channel_mean': (channel_sum/n).tolist(),
             'channel_std': np.sqrt(np.maximum(0., channel_square/n - np.square(channel_sum/n))).tolist(),
             'channel_entropy_outside_fraction': (channel_outside/n).tolist(),
             'signed_histogram': {'edges': edges[::128].tolist(), 'counts': counts.reshape(-1, 128).sum(axis=1).tolist()},
             'absolute_histogram': {'edges': abs_edges[::128].tolist(), 'counts': abs_counts.reshape(-1, 128).sum(axis=1).tolist()}}
    return stats, {'counts': counts, 'sum': sums, 'square_sum': squares, 'centers': centers}


def histogram_metrics(histogram, radius):
    count = histogram['counts']
    x = histogram['centers']
    scale = max(float(radius) / 127, 1e-30)
    y = np.rint(np.clip(x / scale, -128, 127)) * scale
    reference = float(histogram['square_sum'].sum())
    error = float(np.maximum(0., histogram['square_sum'] - 2*y*histogram['sum'] + count*y*y).sum())
    quantized = float((count*y*y).sum())
    dot = float((y*histogram['sum']).sum())
    return {'squared_error': error, 'mae_approx': float((count*np.abs(y-x)).sum()/count.sum()),
            'rmse': float(np.sqrt(error/count.sum())), 'relative_l2': float(np.sqrt(error/reference)) if reference else None,
            'cosine': float(dot/np.sqrt(reference*quantized)) if reference and quantized else None,
            'sqnr_db': float(10*np.log10(reference/error)) if reference and error else None,
            'outside_grid_fraction': float(count[(x < -128*scale) | (x > 127*scale)].sum()/count.sum()),
            'method': 'bin-mean QDQ with exact per-bin moments; approximate at grid crossings'}
