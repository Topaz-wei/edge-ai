"""汇总 H4.1-C 约束读回、实际执行格式、驾驶员 GT、双路径结果及独立性能采样。"""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import numpy as np

import report_h4_profile as profile
from analyze_combined_fp16 import evaluate_outputs
from analyze_selective_fp16 import precision_audit
from detector_reference import ROOT, digest, postprocess, write_json
from evaluate_h4 import SOURCE, validate, ranked_matches, ap
from profile_constraints import DEST
from run_constraints import BASE, OUT, MODES
from run_selective_fp16 import CASES, read, verify, verify_hashes
from validate_int8 import load_raw


def accuracy(folder, samples, frames):
    predictions = []
    for sample in samples:
        boxes, scores = load_raw(
            folder,
            sample['id']
        )
        det = postprocess(
            boxes,
            scores,
            sample['ratio'],
            threshold=.05
        )
        det[:, [0, 2]] = det[:, [0, 2]].clip(
            0,
            sample['width']
        )
        det[:, [1, 3]] = det[:, [1, 3]].clip(
            0,
            sample['height']
        )
        predictions.append(det.tolist())
    total = sum(not h['ignore'] for f in frames for h in f['hands'])
    events = ranked_matches(
        frames,
        predictions,
        .5
    )
    selected = [key for score, key in events if score > float(np.float32(.3))]
    hits = sorted(key for key in selected if key)
    aps = [ap(
        ranked_matches(
            frames,
            predictions,
            t / 100
        ),
        total
    ) for t in range(
        50,
        96,
        5
    )]
    return {'tp': len(hits), 'fp': selected.count(None), 'fn': total - len(hits),
            'ap50': aps[0], 'ap75': aps[5], 'map': float(np.mean(aps)), 'hits': hits}


def audit(folder):
    complete = read(folder / 'complete.json')
    verify_hashes(
        folder,
        complete['files']
    )
    if complete['input_lock_sha256'] != digest(folder.parent / 'input-lock.json'):
        raise ValueError('Lock mismatch')
    config = read(folder / 'config.json')
    meta = read(folder / 'build-meta.json')
    if (meta['config_sha256'] != digest(folder / 'config.json')
            or meta['engine_sha256'] != digest(folder / 'model.engine')
            or meta['cache_sha256'] != digest(Path(config['cache']))
            or not meta['obey_precision_constraints'] or not meta['cache_reads']
            or meta['cache_writes'] or meta['batch_requests']):
        raise ValueError('Engine or cache mismatch')
    result = precision_audit(
        folder,
        config
    )
    result.pop('constraints')
    rows = read(folder / 'application.json')['constraints']
    for requested, actual in zip(
        config['constraints'],
        rows
    ):
        if (requested['name'] != actual['name'] or not actual['verified']
                or any(requested.get(
                    k,
                    1
                ) != actual.get(
                    k,
                    1
                ) for k in ('compute', 'output'))
                or bool(requested.get(
                    'output',
                    1
                )) != bool(actual['outputs'])):
            raise ValueError('Constraint mismatch')
    return {**result, 'build': meta}


def formats(path, modules):
    weights = defaultdict(Counter)
    boundaries = defaultdict(list)
    int8_io = []
    depthwise = {}
    for layer in read(path)['Layers']:
        for tensor in layer['Outputs']:
            if tensor['Name'] in {'811', '870', '923'}:
                boundaries[tensor['Name']].append(tensor['Format/Datatype'])
        if 'Weights' not in layer:
            continue
        group = profile.module(
            layer['Name'],
            modules,
            {}
        )
        if group == 'backbone' and profile.category(layer) == 'depthwise':
            depthwise[layer['Name']] = {
                'type': layer['LayerType'], 'input': layer['Inputs'][0]['Format/Datatype'],
                'output': layer['Outputs'][0]['Format/Datatype']}
        weights[group][layer['Weights']['Type']] += 1
        if group == 'backbone' and any(profile.dtype(t) == 'INT8' for t in layer['Inputs'] + layer['Outputs']):
            int8_io.append(layer['Name'])
    return {'depthwise': depthwise, 'weights': dict(weights), 'outputs': dict(boundaries), 'backbone_int8_io': int8_io}


def layout_cost(run, details):
    # 同为 FP16 时进一步区分线性与通道分块布局，避免把复制计入量化边界。
    layers = read(DEST / (run['label'] + '.layers.json'))['Layers']
    linear = 'Row major linear FP16 format'
    blocked = 'Channel major FP16 format where channel % 8 == 0'
    costs = {}
    for layer in layers:
        if layer['LayerType'] != 'Reformat':
            continue
        src = layer['Inputs'][0]['Format/Datatype']
        dst = layer['Outputs'][0]['Format/Datatype']
        if {src, dst} == {linear, blocked}:
            costs[layer['Name']] = details[layer['Name']]
    return costs


def performance():
    profile.DEST = DEST
    verify_hashes(
        DEST,
        read(DEST / 'complete.json')
    )
    manifest = read(DEST / 'manifest.json')
    verify(manifest['sources'])
    modules, outputs = profile.mapping()
    runs = defaultdict(list)
    for run in manifest['runs']:
        result, details = profile.summarize(
            run,
            modules,
            outputs
        )
        costs = layout_cost(
            run,
            details
        )
        result['ms']['linear_blocked8'] = sum(item['ms'] for item in costs.values())
        result['counts']['linear_blocked8'] = len(costs)
        result['layout_layers'] = costs
        runs[run['mode']].append(result)
    summary = {}
    for mode, rows in runs.items():
        if len(rows) != 3 or any(r['counts'] != rows[0]['counts'] for r in rows):
            raise ValueError(mode)
        for row in rows:
            row['ms']['remaining'] = row['ms']['total'] - row['ms']['reformat']
        summary[mode] = {
            'runs': rows, 'qps': median(r['qps'] for r in rows),
            'ms': {key: median(r['ms'][key] for r in rows) for key in rows[0]['ms']},
            'formats': formats(
                DEST / f'0_{mode}.layers.json',
                modules
            )}
    return summary


def main():
    verify(read(OUT / 'input-lock.json'))
    samples = read(CASES)['samples']
    data = read(SOURCE)
    validate(
        data,
        samples
    )
    results = performance()
    for mode in ['fp16', 'p0'] + MODES:
        row = results[mode]
        if mode == 'fp16':
            tensors = ROOT / 'validation/h1-h2/fp16-tensor'
        else:
            folder = BASE / 'backbone' if mode == 'p0' else OUT / mode
            row['audit'] = audit(folder)
            row['ort'] = evaluate_outputs(folder)['summary']
            tensors = folder / 'tensor'
        gt = accuracy(
            tensors,
            samples,
            data['frames']
        )
        row['gt'] = gt
        if mode in ('fp16', 'p0'):
            baseline = data['results']['fp16' if mode == 'fp16' else 'backbone']
            if any(abs(gt[k] - baseline[k]) > 1e-10 for k in gt if k != 'hits'):
                raise ValueError('Baseline drift')
        for ref in ['fp16', 'p0']:
            if ref == 'p0' and mode == 'fp16':
                continue
            hits = set(results[ref]['gt']['hits'])
            row[ref + '_lost'] = sorted(hits - set(gt['hits']))
            row[ref + '_gained'] = sorted(set(gt['hits']) - hits)
    write_json(
        ROOT / 'benchmarks/h4-constraints.json',
        {'results': results, 'validation_used': False, 'gt_sha256': digest(SOURCE),
                'input_lock_sha256': digest(OUT / 'input-lock.json'),
                'profile_sha256': digest(DEST / 'complete.json'),
                'analysis': {name: digest(ROOT / 'scripts' / name) for name in
                             ['report_constraints.py', 'evaluate_h4.py', 'report_h4_profile.py',
                              'analyze_combined_fp16.py']}}
    )


if __name__ == '__main__':
    main()
