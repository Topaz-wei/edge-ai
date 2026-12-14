# 独立输出分支的纯CPU统计，所有候选按相同anchor索引比较，空前景不伪造零误差。
import numpy as np

THRESHOLDS = [0.05, 0.1, 0.2, 0.3]


def checked(values):
    result = np.asarray(values, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite diagnostic values')
    return result


def magnitude(values):
    values = checked(values).reshape(-1)
    if not len(values):
        return {'count': 0}
    return {'count': len(values), 'mean': float(values.mean()), 'median': float(np.median(values)),
            'p95': float(np.quantile(values, 0.95)), 'max': float(values.max())}


def signed_error(delta):
    delta = checked(delta).reshape(-1)
    if not len(delta):
        return {'count': 0}
    return {'count': len(delta), 'signed_mean': float(delta.mean()), 'mae': float(np.abs(delta).mean()),
            'rmse': float(np.sqrt(np.square(delta).mean())), 'p95_abs': float(np.quantile(np.abs(delta), .95)),
            'max_abs': float(np.abs(delta).max())}


def score_statistics(scores):
    scores = checked(scores).reshape(-1)
    if not len(scores):
        raise ValueError('Empty score tensor')
    return {'maximum': float(scores.max()), 'mean': float(scores.mean()), 'p95': float(np.quantile(scores, .95)),
            'above': {str(t): int(np.count_nonzero(scores > float(np.float32(t)))) for t in THRESHOLDS},
            'histogram': {'edges': np.linspace(0, 1, 101).tolist(),
                          'underflow_count': int(np.count_nonzero(scores < 0)),
                          'overflow_count': int(np.count_nonzero(scores > 1)),
                          'counts': np.histogram(scores, bins=np.linspace(0, 1, 101))[0].tolist()}}


def bbox_statistics(reference, actual, ratio):
    reference, actual = checked(reference), checked(actual)
    if reference.shape != actual.shape or reference.ndim != 2 or reference.shape[1] != 4:
        raise ValueError('Expected matching Nx4 boxes')
    if ratio <= 0 or not np.isfinite(ratio):
        raise ValueError('Invalid resize ratio')
    if not len(reference):
        return {'count': 0}
    delta = actual - reference
    center = np.linalg.norm((delta[:, :2] + delta[:, 2:]) / 2, axis=1)
    width = delta[:, 2] - delta[:, 0]
    height = delta[:, 3] - delta[:, 1]
    return {'count': len(reference),
            'coordinates_input_px': {name: signed_error(delta[:, i]) for i, name in enumerate(['x1', 'y1', 'x2', 'y2'])},
            'center_input_px': magnitude(center), 'center_source_px': magnitude(center / ratio),
            'width_delta_input_px': signed_error(width), 'height_delta_input_px': signed_error(height),
            'width_delta_source_px': signed_error(width / ratio), 'height_delta_source_px': signed_error(height / ratio),
            'actual_nonpositive_size_count': int(np.count_nonzero((actual[:, 2] <= actual[:, 0]) | (actual[:, 3] <= actual[:, 1])))}
