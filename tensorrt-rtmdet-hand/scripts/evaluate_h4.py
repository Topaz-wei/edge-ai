# 从冻结输出复算驾驶员人工审核指标，并按真实手框跟踪新增命中与漏检。
from pathlib import Path
import numpy as np

from detector_reference import ROOT, digest, write_json
from prepare_h4_review import frozen_predictions
from run_range_intervention import verify
from run_selective_fp16 import CASES, read

SOURCE = ROOT / 'datasets/driver-reviewed.json'


def validate(
    data,
    samples
):
    if data['scope'] != 'driver' or data['format'] != 'xyxy 360x640':
        raise ValueError('Unexpected scope or coordinates')
    frames = data['frames']
    if len(frames) != len(samples) or len(samples) != 46:
        raise ValueError('Incomplete development set')
    for frame, sample in zip(
        frames,
        samples
    ):
        if (frame['reviewed'] is not True or frame['id'] != sample['id']
                or frame['sha256'] != digest(Path(sample['image']))):
            raise ValueError('Review or image mismatch ' + sample['id'])
        for hand in frame['hands']:
            x, y, r, b = hand['box']
            if not (0 <= x < r <= sample['width'] and 0 <= y < b <= sample['height']
                    and type(hand['ignore']) is bool):
                raise ValueError('Invalid hand ' + sample['id'])


def ranked_matches(
    frames,
    outputs,
    threshold
):
    events = []
    for frame, boxes in zip(
        frames,
        outputs
    ):
        hands = frame['hands']
        targets = np.asarray(
            [h['box'] for h in hands],
            dtype=float
        ).reshape((-1, 4))
        wh = targets[:, 2:] - targets[:, :2]
        areas = wh[:, 0] * wh[:, 1]
        ignored = np.array(
            [h['ignore'] for h in hands],
            dtype=bool
        )
        available = ~ignored
        for box in sorted(
            boxes,
            key=lambda row: -row[4]
        ):
            x, y, r, b, score = box
            area = (r - x) * (b - y)
            if area <= 0:
                continue
            extent = np.minimum(
                targets[:, 2:],
                [r, b]
            ) - np.maximum(
                targets[:, :2],
                [x, y]
            )
            inter = np.maximum(
                extent,
                0
            ).prod(axis=1)
            iou = inter / (areas + area - inter)
            indices = np.flatnonzero(available & (iou >= threshold))
            target = None
            if len(indices):
                index = indices[::-1][iou[indices[::-1]].argmax()]
                available[index] = False
                target = f"{frame['id']}/{index + 1}"
            elif np.any(inter[ignored] >= area * .5):
                continue
            events.append((score, target))
    return sorted(
        events,
        key=lambda item: -item[0]
    )


def ap(
    events,
    count
):
    hits = np.cumsum([target is not None for _, target in events])
    precision = hits / np.arange(
        1,
        len(events) + 1
    )
    return float(np.mean([precision[hits * 100 >= i * count].max(initial=0)
                          for i in range(101)]))


def main():
    verify(read(ROOT / 'experiments/h3_selective_fp16/input-lock.json'))
    data = read(SOURCE)
    samples = read(CASES)['samples']
    validate(
        data,
        samples
    )
    frames = data['frames']
    areas = {f"{frame['id']}/{i + 1}": (r - x) * (b - y)
             for frame in frames for i, hand in enumerate(frame['hands'])
             for x, y, r, b in [hand['box']] if not hand['ignore']}
    total = len(areas)
    results = {}
    for mode, outputs in frozen_predictions(samples).items():
        events = ranked_matches(
            frames,
            outputs,
            .5
        )
        aps = [ap(
            ranked_matches(
                frames,
                outputs,
                t / 100
            ),
            total
        ) for t in range(
            50,
            96,
            5
        )]
        sweep = {}
        for threshold in [.3, .25, .2, .15, .1, .05]:
            selected = [key for score, key in events if score > float(np.float32(threshold))]
            matched = {key for key in selected if key}
            sweep[str(threshold)] = {'tp': len(matched), 'fp': selected.count(None)}
            if threshold == .3:
                missing = sorted(areas.keys() - matched)
        tp, fp = sweep['0.3'].values()
        summary = {'total': total, 'tp': tp, 'fp': fp, 'fn': total - tp,
                   'precision': tp / (tp + fp) if tp + fp else None, 'recall': tp / total,
                   'ap50': aps[0], 'ap75': aps[5], 'map': float(np.mean(aps))}
        for key, value in summary.items():
            if abs(data['results'][mode][key] - value) > 1e-10:
                raise ValueError('Export mismatch ' + mode + '/' + key)
        results[mode] = {'summary': summary, 'missing': missing, 'sweep': sweep}
    baseline = set(results['fp16']['missing'])
    for result in results.values():
        missing = set(result['missing'])
        result['gained'] = sorted(baseline - missing)
        result['lost'] = sorted(missing - baseline)
    write_json(
        ROOT / 'benchmarks/h4-reviewed.json',
        {'source_sha256': digest(SOURCE), 'images': len(frames), 'areas_px2': areas,
                'results': results, 'validation_used': False}
    )


if __name__ == '__main__':
    main()
