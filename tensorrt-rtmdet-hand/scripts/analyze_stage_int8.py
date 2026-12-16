# 检查允许量化的卷积和实际权重类型，同时保留各图的门槛失败原因。
import re
import numpy as np
from validate_int8 import load_raw
from detector_reference import postprocess, iou
from run_selective_fp16 import CASES
from pathlib import Path

from analyze_combined_fp16 import evaluate
from detector_reference import ROOT, digest, write_json
from run_range_intervention import verify
from run_selective_fp16 import read
from run_stage_int8 import OUT, MODES


def anchor_indices(
    boxes,
    scores,
    ratio,
    detections
):
    # 按解码后的四坐标和分数反查原始索引，拒绝重复匹配。
    indices = []
    coords = boxes.astype(float) / ratio
    for det in detections:
        matches = np.flatnonzero((scores == det[4]) & (coords == det[:4]).all(axis=1))
        if len(matches) != 1:
            raise ValueError('Ambiguous anchor')
        indices.append(int(matches[0]))
    return indices


def trace_matches(
    folder,
    records
):
    for sample, row in zip(
        read(CASES)['samples'],
        records
    ):
        name = sample['id']
        assert name == row['sample_id']
        ratio = sample['ratio']
        boxes, scores = load_raw(
            folder / 'tensor',
            name
        )
        decoded = postprocess(
            boxes,
            scores,
            ratio
        )
        actual = anchor_indices(
            boxes,
            scores,
            ratio,
            decoded
        )
        with np.load(ROOT / 'validation/h0' / (name + '.npz')) as ref:
            golden = ref['boxes'].reshape((-1, 4))
            expected = anchor_indices(
                golden,
                ref['scores'].flatten(),
                ratio,
                ref['decoded']
            )
        for pair in row['matched']:
            index = expected[pair['reference_index']]
            pair['ort_anchor'] = index
            pair['engine_anchor'] = actual[pair['actual_index']]
            pair['same_anchor_iou'] = float(iou(
                golden[index],
                boxes[index:index + 1]
            )[0])


def analyze(mode):
    folder = OUT / mode
    result = evaluate(folder)
    trace_matches(
        folder,
        result['per_image']
    )
    config = read(folder / 'config.json')
    allowed = set(config['allowed_convs'])
    evidence = {}
    for layer in read(folder / 'layers.json')['Layers']:
        if 'Weights' not in layer:
            continue
        for name in re.findall(
            r'\bConv_\d+\b',
            layer['Name']
        ):
            if name in allowed:
                evidence[name] = layer
            elif layer['Weights']['Type'] == 'Int8':
                raise ValueError('Unexpected INT8 convolution ' + name)
    if set(evidence) != allowed:
        raise ValueError('Incomplete stage mapping')
    result['stage_layers'] = evidence
    gate = config['gate']
    failures = {}
    for row in result['per_image']:
        reasons = [key for key in ['missing', 'extra'] if row[key]]
        pairs = row['matched']
        if any(pair['iou'] < gate['min_iou'] for pair in pairs):
            reasons.append('iou')
        if any(abs(pair['score_delta']) > gate['max_score_delta'] for pair in pairs):
            reasons.append('score')
        if any(pair['center_normalized'] > gate['max_center_normalized'] for pair in pairs):
            reasons.append('center')
        if reasons:
            failures[row['sample_id']] = reasons
    result['failed_images'] = failures
    print(
        mode,
        result['summary'],
        result['audit']['reported_weight_types'],
        failures,
        flush=True
    )
    return result


if __name__ == '__main__':
    verify(read(OUT / 'input-lock.json'))
    results = {mode: analyze(mode) for mode in MODES}
    write_json(
        ROOT / 'benchmarks/h3-stage-int8.json',
        {'results': results, 'development_images': 46, 'validation_used': False,
         'input_lock_sha256': digest(OUT / 'input-lock.json'),
         'analysis_sha256': digest(Path(__file__)),
         'metrics_sha256': digest(ROOT / 'scripts/analyze_combined_fp16.py')}
    )
