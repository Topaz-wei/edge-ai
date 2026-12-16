"""复核 H4.1-D 的逐层实现与量化边界，比较同轮性能和人工审核手框。"""
import re
from pathlib import Path

import numpy as np

import report_constraints as metrics
from detector_reference import ROOT, digest, write_json
from evaluate_h4 import SOURCE, validate
from profile_h4_depthwise import DEST
from run_h4_depthwise import OUT, P3, P5
from run_selective_fp16 import CASES, read, verify


def depthwise(path):
    targets = set(read(OUT / 'released.json'))
    layers = read(path)['Layers']
    result = {}
    for layer in layers:
        if 'Weights' not in layer:
            continue
        for name in targets.intersection(re.findall(
            r'\bConv_\d+\b',
            layer['Name']
        )):
            if name in result or metrics.profile.category(layer) != 'depthwise':
                raise ValueError(name)
            result[name] = {
                'execution': layer['Name'], 'type': layer['LayerType'],
                'weight': layer['Weights']['Type'],
                'input': layer['Inputs'][0]['Format/Datatype'],
                'output': layer['Outputs'][0]['Format/Datatype']}
    if set(result) != targets:
        raise ValueError(targets - result.keys())
    return result


def compare_config():
    base = read(P3 / 'config.json')
    released = set(read(OUT / 'released.json'))
    base['constraints'] = [row for row in base['constraints'] if row['name'] not in released]
    base['mode'] = 'p5'
    if base != read(P5 / 'config.json') or len(base['constraints']) != 37:
        raise ValueError('Unexpected change from P3')


def sweep(box_folder, score_folder, samples, frames):
    # 在 NMS 之前按相同候选位置换分支，保持原始坐标缩放与忽略规则。
    predictions = []
    for sample in samples:
        boxes, _ = metrics.load_raw(
            box_folder,
            sample['id']
        )
        _, scores = metrics.load_raw(
            score_folder,
            sample['id']
        )
        det = metrics.postprocess(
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
    events = metrics.ranked_matches(
        frames,
        predictions,
        .5
    )
    result = {}
    for threshold in [.3, .25, .2, .15, .1, .05]:
        selected = [key for score, key in events if score > float(np.float32(threshold))]
        fp = selected.count(None)
        result[str(threshold)] = {'tp': len(selected) - fp, 'fp': fp}
    return result


def main():
    verify(read(OUT / 'input-lock.json'))
    compare_config()
    samples = read(CASES)['samples']
    data = read(SOURCE)
    validate(
        data,
        samples
    )
    metrics.DEST = DEST
    results = metrics.performance()
    old = read(ROOT / 'benchmarks/h4-constraints.json')['results']
    for mode, folder in [('fp16', None), ('p3', P3), ('p5', P5)]:
        row = results[mode]
        row['depthwise'] = depthwise(DEST / f'0_{mode}.layers.json')
        if folder is None:
            tensors = ROOT / 'validation/h1-h2/fp16-tensor'
        else:
            row['audit'] = metrics.audit(folder)
            if row['depthwise'] != depthwise(folder / 'layers.json'):
                raise ValueError('Inspector mismatch')
            row['ort'] = metrics.evaluate_outputs(folder)['summary']
            tensors = folder / 'tensor'
        gt = metrics.accuracy(
            tensors,
            samples,
            data['frames']
        )
        row['gt'] = gt
        row['sweep'] = sweep(
            tensors,
            tensors,
            samples,
            data['frames']
        )
        if any(row['sweep']['0.3'][key] != gt[key] for key in ('tp', 'fp')):
            raise ValueError('Threshold mismatch')
        if mode in ('fp16', 'p3') and gt != old[mode]['gt']:
            raise ValueError('H4.1-C baseline mismatch')
    for ref in ('fp16', 'p3'):
        before = set(results[ref]['gt']['hits'])
        after = set(results['p5']['gt']['hits'])
        results['p5'][ref + '_lost'] = sorted(before - after)
        results['p5'][ref + '_gained'] = sorted(after - before)
    swaps = {'p3_boxes_p5_scores': sweep(
        P3 / 'tensor',
        P5 / 'tensor',
        samples,
        data['frames']
    ),
             'p5_boxes_p3_scores': sweep(
                 P5 / 'tensor',
                 P3 / 'tensor',
                 samples,
                 data['frames']
             )}
    scripts = ['report_h4_depthwise.py', 'report_constraints.py', 'evaluate_h4.py',
               'analyze_combined_fp16.py', 'report_h4_profile.py']
    write_json(
        ROOT / 'benchmarks/h4-depthwise.json',
        {'results': results, 'swaps': swaps, 'validation_used': False, 'gt_sha256': digest(SOURCE),
                'analysis': {name: digest(ROOT / 'scripts' / name) for name in scripts},
                'input_lock_sha256': digest(OUT / 'input-lock.json'),
                'profile_sha256': digest(DEST / 'complete.json')}
    )


if __name__ == '__main__':
    main()
