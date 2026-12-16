# 本文件核验模块回退的真实执行证据、双路径一致性与检测恢复，不把可见格式等同全部内部算术。
import json
import re
from pathlib import Path

import cv2
import numpy as np

from detector_reference import ROOT, digest, write_json, postprocess
from validate_int8 import load_raw, summarize, verify_hashes, layer_category
from validate_stages import match, raw_error, read_cpp
from branch_metrics import bbox_statistics, magnitude
from run_selective_fp16 import OUT, HISTORY, CASES, MODES, read
from run_range_intervention import verify
from analyze_range_intervention import inspector_difference
from collections import Counter


def precision_audit(folder, config):
    layers = read(folder / 'layers.json')['Layers']
    application = read(folder / 'application.json')
    if application['range_count'] != len(config['ranges']):
        raise ValueError('Range count mismatch')
    if application['constraint_count'] != len(config['constraints']):
        raise ValueError('Constraint count mismatch')
    expected = {row['name']: row['precision'] for row in config['constraints']}
    if {row['name']: row['precision'] for row in application['constraints']} != expected:
        raise ValueError('Constraint application mismatch')
    requested_ranges = {row['name']: float(np.float32(row['R'])) for row in config['ranges']}
    if {row['name']: row['R'] for row in application['ranges']} != requested_ranges:
        raise ValueError('Range application mismatch')
    evidence = []
    for constraint in config['constraints']:
        pattern = re.compile(r'(?<![A-Za-z0-9_])' + re.escape(constraint['name']) + r'(?![A-Za-z0-9_])')
        found = [layer for layer in layers if pattern.search(layer['Name'])]
        weights = [layer.get('Weights', {}).get('Type') for layer in found if 'Weights' in layer]
        # 卷积必须能映射到真实执行层，且不能仍报告 INT8 权重。
        if constraint['op'] == 'Conv' and (not weights or any(value not in ['Half', 'Float'] for value in weights)):
            raise ValueError('Unverified protected convolution: ' + constraint['name'] + str(weights))
        evidence.append({**constraint, 'mapping': 'visible' if found else 'fused_or_unresolved',
                         'execution_layers': found})
    return {
        'execution_layers': len(layers),
        'visible_io_categories': dict(Counter(layer_category([tensor.get('Format/Datatype', '')
                                     for tensor in layer.get('Inputs', []) + layer.get('Outputs', [])]) for layer in layers)),
        'reported_weight_types': dict(Counter(layer['Weights']['Type'] for layer in layers if 'Weights' in layer)),
        'protected_convolutions': sum(row['op'] == 'Conv' for row in config['constraints']),
        'constraints': evidence,
        'meaning': 'OBEY constraints plus Inspector mapping; visible I/O does not expose every internal operation.'
    }


def gate_passed(row, gate):
    return (row['missing'] == gate['missing'] and row['extra'] == gate['extra']
            and row['min_iou'] is not None and row['min_iou'] >= gate['min_iou']
            and row['max_score_delta'] <= gate['max_score_delta']
            and row['max_center_normalized'] <= gate['max_center_normalized'])


def main():
    verify(read(OUT / 'input-lock.json'))
    samples = read(CASES)['samples']
    gate = read(HISTORY / 'd2/config.json')['gate']
    folders = {'historical_fp16': ROOT / 'validation/h1-h2/fp16-tensor',
               'historical_d2': HISTORY / 'd2/tensor'}
    audits = {}
    for mode in MODES:
        folder = OUT / mode
        complete = read(folder / 'complete.json')
        if complete['input_lock_sha256'] != digest(OUT / 'input-lock.json'):
            raise ValueError('Completion lock mismatch')
        verify_hashes(
            folder,
            complete['files']
        )
        config = read(folder / 'config.json')
        meta = read(folder / 'build-meta.json')
        if meta['config_sha256'] != digest(folder / 'config.json') or meta['engine_sha256'] != digest(folder / 'model.engine'):
            raise ValueError('Build identity mismatch')
        if meta['cache_writes'] or meta['batch_requests']:
            raise ValueError('Unexpected calibration activity')
        audits[mode] = precision_audit(
            folder,
            config
        )
        folders[mode] = folder / 'tensor'
    arrays = {mode: [[], []] for mode in ['ort'] + list(folders)}
    records = {mode: [] for mode in folders}
    checks = {mode: {'input_max_abs': 0., 'dual_path_raw_max_abs': 0., 'cpp_decode_max_abs': 0.} for mode in MODES}
    review = OUT / 'review'
    review.mkdir(exist_ok=True)
    html = []
    for sample in samples:
        name = sample['id']
        golden = np.load(ROOT / 'validation/h0' / (name + '.npz'))
        values = {'ort': (golden['boxes'].reshape(-1, 4), golden['scores'].reshape(-1))}
        values.update({mode: load_raw(folder, name) for mode, folder in folders.items()})
        detections = {mode: postprocess(value[0], value[1], sample['ratio']) for mode, value in values.items()}
        if not np.array_equal(detections['ort'], golden['decoded']):
            raise ValueError('Reference postprocess mismatch')
        for mode, value in values.items():
            for index in range(2):
                if not np.isfinite(value[index]).all():
                    raise ValueError('Nonfinite output')
                arrays[mode][index].append(value[index])
        for mode in folders:
            row = match(
                detections['ort'],
                detections[mode],
                max(sample['width'], sample['height'])
            )
            row['sample_id'] = name
            row['anchor_threshold_flips'] = int(np.count_nonzero((values['ort'][1] > np.float32(.3)) != (values[mode][1] > np.float32(.3))))
            records[mode].append(row)
        for mode in MODES:
            reference_input = np.fromfile(sample['tensor'], dtype=np.float32)
            for route in ['tensor', 'image']:
                folder = OUT / mode / route
                actual_input = np.fromfile(folder / (name + '_input.bin'), dtype=np.float32)
                if actual_input.shape != reference_input.shape or not np.isfinite(actual_input).all():
                    raise ValueError('Invalid input')
                checks[mode]['input_max_abs'] = max(checks[mode]['input_max_abs'], float(np.abs(reference_input - actual_input).max()))
                actual = load_raw(folder, name)
                for index in range(2):
                    if not np.isfinite(actual[index]).all():
                        raise ValueError('Nonfinite dual path output')
                    checks[mode]['dual_path_raw_max_abs'] = max(checks[mode]['dual_path_raw_max_abs'], float(np.abs(actual[index] - values[mode][index]).max()))
                cpp = read_cpp(folder / (name + '_detections.csv'))
                if cpp.shape != detections[mode].shape:
                    raise ValueError('C++ detection shape mismatch')
                error = float(np.abs(cpp - detections[mode]).max()) if len(cpp) else 0.
                checks[mode]['cpp_decode_max_abs'] = max(checks[mode]['cpp_decode_max_abs'], error)
        panels = []
        image = cv2.imread(sample['image'])
        for mode in values:
            canvas = image.copy()
            for box in detections[mode]:
                start = tuple(np.rint(box[:2]).astype(int))
                end = tuple(np.rint(box[2:4]).astype(int))
                cv2.rectangle(canvas, start, end, (40, 220, 80), 2)
                cv2.putText(canvas, f'{box[4]:.3f}', start, cv2.FONT_HERSHEY_SIMPLEX, .5, (40, 220, 80), 1)
            filename = name + '-' + mode + '.jpg'
            if not cv2.imwrite(str(review / filename), canvas):
                raise ValueError('Cannot write review image')
            panels.append(f'<figure><figcaption>{mode}: {len(detections[mode])}</figcaption><a href="{filename}"><img src="{filename}"></a></figure>')
        html.append(f'<section><h2>{name}</h2><div class="grid">' + ''.join(panels) + '</div></section>')
    for check in checks.values():
        if check['input_max_abs'] != 0 or check['dual_path_raw_max_abs'] != 0 or check['cpp_decode_max_abs'] >= 1e-6:
            raise ValueError('Dual-path consistency failed')
    arrays = {mode: [np.concatenate(value) for value in values] for mode, values in arrays.items()}
    foreground = arrays['ort'][1] > np.float32(.3)
    if int(foreground.sum()) != 575 or len(samples) != 46:
        raise ValueError('Development population mismatch')
    summaries = {}
    for mode in folders:
        summary = summarize(records[mode])
        summary['matched'] = summary['reference_boxes'] - summary['missing']
        summary['gate_passed'] = gate_passed(summary, gate)
        summary['raw'] = {label: raw_error(arrays['ort'][index], arrays[mode][index]) for index, label in enumerate(['boxes', 'scores'])}
        summary['fixed_foreground_scores'] = magnitude(arrays[mode][1][foreground])
        summary['foreground_score_error'] = raw_error(arrays['ort'][1][foreground], arrays[mode][1][foreground])
        box = bbox_statistics(arrays['ort'][0][foreground], arrays[mode][0][foreground], 1.)
        summary['fixed_foreground_boxes'] = {key: value for key, value in box.items() if 'source_px' not in key}
        summary['by_stride'] = {}
        for stride, begin, end in [(8, 0, 1600), (16, 1600, 2000), (32, 2000, 2100)]:
            indices = np.arange(len(foreground)) % 2100
            mask = foreground & (indices >= begin) & (indices < end)
            summary['by_stride'][str(stride)] = {'foreground_count': int(mask.sum()),
                'score_error': raw_error(arrays['ort'][1][mask], arrays[mode][1][mask]) if mask.any() else None,
                'boxes_error': raw_error(arrays['ort'][0][mask], arrays[mode][0][mask]) if mask.any() else None}
        summaries[mode] = summary
    pairs = [('repeat_vs_historical_d2', 'historical_d2', 'd2_repeat'),
             ('control_vs_historical_fp16', 'historical_fp16', 'fp16_control')]
    differences = {label: {name: raw_error(arrays[left][index], arrays[right][index])
                          for index, name in enumerate(['boxes', 'scores'])} for label, left, right in pairs}
    report = {'development_images': 46, 'validation_used': False, 'gate': gate,
              'summary': summaries, 'checks': checks, 'per_image': records, 'precision_audits': audits,
              'raw_rebuild_differences': differences,
              'inspector_differences': {mode: inspector_difference(HISTORY / 'd2/layers.json', OUT / mode / 'layers.json') for mode in MODES},
              'input_lock_sha256': digest(OUT / 'input-lock.json'),
              'meaning': 'Deployment consistency versus ORT, not GT AP. Incoming module boundaries may already carry INT8 error.'}
    write_json(
        ROOT / 'benchmarks/h3-selective-fp16.json',
        report
    )
    (review / 'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Selective FP16</title><style>body{font:16px system-ui;margin:24px}.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}figure{margin:0}img{width:100%}section{margin:24px 0}</style><h1>模块级 Selective FP16：46张开发图</h1><p>ORT部署一致性；固定阈值0.3；人工评审待进行；未使用Final Validation。</p>' + ''.join(html))
    write_json(
        OUT / 'analysis-complete.json',
        {'report_sha256': digest(ROOT / 'benchmarks/h3-selective-fp16.json'),
         'review_files': {path.name: digest(path) for path in review.iterdir() if path.is_file()}}
    )
    print(json.dumps({mode: {key: row[key] for key in ['matched', 'missing', 'extra', 'min_iou', 'max_score_delta', 'gate_passed']} for mode, row in summaries.items()}, indent=2))


if __name__ == '__main__':
    main()
