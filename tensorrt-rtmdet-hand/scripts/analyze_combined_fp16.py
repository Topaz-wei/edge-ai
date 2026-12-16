# 核对两组组合回退的执行精度、双路径结果和固定前景误差。
import re
from collections import Counter
from pathlib import Path

import numpy as np

from analyze_selective_fp16 import gate_passed, precision_audit
from detector_reference import ROOT, digest, postprocess, write_json
from run_combined_fp16 import BASE, OUT, PAIRS
from run_range_intervention import verify
from run_selective_fp16 import CASES, read
from validate_int8 import load_raw, summarize, verify_hashes
from validate_stages import match, read_cpp


def inspect_engine(folder):
    complete = read(folder / 'complete.json')
    verify_hashes(
        folder,
        complete['files']
    )
    if complete['input_lock_sha256'] != digest(folder.parent / 'input-lock.json'):
        raise ValueError('Source lock mismatch')
    config = read(folder / 'config.json')
    meta = read(folder / 'build-meta.json')
    if (meta['config_sha256'] != digest(folder / 'config.json')
            or meta['engine_sha256'] != digest(folder / 'model.engine')
            or not meta['obey_precision_constraints'] or not meta['cache_reads']
            or meta['cache_writes'] or meta['batch_requests']):
        raise ValueError('Build identity or calibration mismatch')
    audit = precision_audit(
        folder,
        config
    )
    for row in audit.pop('constraints'):
        if row['op'] != 'Conv':
            continue
        for layer in row['execution_layers']:
            if 'Weights' in layer:
                for tensor in layer['Inputs'] + layer['Outputs']:
                    if 'INT8' in tensor['Format/Datatype'].upper():
                        raise ValueError('Protected convolution has INT8 I/O')
    plan = read(BASE / 'module-plan.json')
    protected = {row['name'] for row in config['constraints']}
    expected = {row['name'] for group in ['backbone', 'neck', 'head']
                for row in plan[group]['constraints']
                if row['op'] == 'Conv' and row['name'] not in protected}
    remaining = {'e1': 'head', 'e2': 'neck'}.get(
        folder.name,
        'outside_protected_blocks'
    )
    layers = read(folder / 'layers.json')['Layers']
    actual = {}
    for layer in layers:
        if 'Weights' in layer:
            for name in re.findall(r'\bConv_\d+\b', layer['Name']):
                if name in expected:
                    actual[name] = layer['Weights']['Type']
    audit['remaining_module'] = remaining
    audit['remaining_weights'] = dict(Counter(actual.values()))
    audit['unmapped'] = sorted(expected - actual.keys())
    audit['build'] = meta
    return audit


def evaluate_outputs(folder):
    records = []
    errors = []
    swaps = {'ort_boxes': [], 'ort_scores': []}
    for sample in read(CASES)['samples']:
        name = sample['id']
        ref = np.load(ROOT / 'validation/h0' / (name + '.npz'))
        boxes, scores = load_raw(
            folder / 'tensor',
            name
        )
        decoded = postprocess(
            boxes,
            scores,
            sample['ratio']
        )
        for route in ['tensor', 'image']:
            path = folder / route
            if (path / (name + '_input.bin')).read_bytes() != Path(sample['tensor']).read_bytes():
                raise ValueError('Input mismatch')
            other = load_raw(
                path,
                name
            )
            for a, b in zip(
                [boxes, scores],
                other
            ):
                if not np.isfinite(b).all() or not np.array_equal(
                    a,
                    b
                ):
                    raise ValueError('Dual path mismatch')
            cpp = read_cpp(path / (name + '_detections.csv'))
            if cpp.shape != decoded.shape or (len(cpp) and np.abs(cpp - decoded).max() >= 1e-6):
                raise ValueError('Decode mismatch')
        row = match(
            ref['decoded'],
            decoded,
            max(
                sample['width'],
                sample['height']
            )
        )
        row['sample_id'] = name
        target = ref['scores'].reshape(-1)
        mask = target > np.float32(.3)
        row['anchor_threshold_flips'] = int(np.count_nonzero(mask != (scores > np.float32(.3))))
        records.append(row)
        # 交换同位置的框和分数，观察冻结后处理下两条分支各自造成的差异。
        for key, pair in [
            ('ort_boxes', (ref['boxes'].reshape((-1, 4)), scores)),
            ('ort_scores', (boxes, target))
        ]:
            mixed = postprocess(
                *pair,
                sample['ratio']
            )
            comparison = match(
                ref['decoded'],
                mixed,
                max(
                    sample['width'],
                    sample['height']
                )
            )
            if comparison['missing'] or comparison['extra']:
                swaps[key].append({
                    'sample': name,
                    'missing': comparison['missing'],
                    'extra': comparison['extra']
                })
        delta = boxes[mask].astype(float) - ref['boxes'].reshape((-1, 4))[mask]
        center = np.linalg.norm(
            (delta[:, :2] + delta[:, 2:]) / 2,
            axis=1
        )
        errors.append(np.column_stack([np.abs(scores[mask] - target[mask]), center]))
    result = summarize(records)
    values = np.concatenate(errors)
    if len(records) != 46 or len(values) != 575 or result['reference_boxes'] != 55:
        raise ValueError('Population mismatch')
    result['matched'] = 55 - result['missing']
    result['score_mae'], result['center_mean_px'] = values.mean(axis=0).tolist()
    result['gate_passed'] = gate_passed(
        result,
        read(folder / 'config.json')['gate']
    )
    return {'swap_discrepancies': swaps, 'summary': result, 'per_image': records}


def evaluate(folder):
    return {**evaluate_outputs(folder), "audit": inspect_engine(folder)}


if __name__ == '__main__':
    verify(read(OUT / 'input-lock.json'))
    results = {mode: evaluate(OUT / mode) for mode in PAIRS}
    write_json(
        ROOT / 'benchmarks/h3-combined-fp16.json',
        {'results': results, 'input_lock_sha256': digest(OUT / 'input-lock.json'),
         'analysis_sha256': digest(Path(__file__)), 'development_images': 46, 'validation_used': False}
    )
    for mode, row in results.items():
        print(
            mode,
            row['summary'],
            row['audit']['remaining_weights'],
            row['audit']['unmapped']
        )
