# 核验D1/D2来源、双路径、实际INT8边界和检测精度；不以孤立QDQ收益替代Engine结果。
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import onnx

from detector_reference import ROOT, digest, write_json, postprocess
from validate_int8 import load_raw, summarize, verify_hashes, layer_category
from validate_stages import match, raw_error, read_cpp
from branch_metrics import score_statistics, magnitude, bbox_statistics
from network_range_inventory import safe_reformat_alias
from run_range_intervention import OUT, C2, verify


def read_json(path):
    return json.loads(path.read_text())


def inspector_summary(path, targets, shapes):
    layers = read_json(path)['Layers']
    aliases = {row['tensor']: {row['tensor']} for row in targets}
    changed = True
    while changed:
        changed = False
        for layer in layers:
            inputs = layer.get('Inputs', [])
            outputs = layer.get('Outputs', [])
            if layer.get('LayerType') != 'Reformat' or len(inputs) != 1 or len(outputs) != 1:
                continue
            if not safe_reformat_alias(inputs[0], outputs[0], shapes):
                continue
            pair = {inputs[0]['Name'], outputs[0]['Name']}
            for names in aliases.values():
                if pair & names and not pair <= names:
                    names.update(pair)
                    changed = True
    boundaries = []
    for target in targets:
        evidence = []
        for layer in layers:
            for direction in ['Inputs', 'Outputs']:
                for tensor in layer.get(direction, []):
                    if tensor['Name'] in aliases[target['tensor']] and tensor['Dimensions'] == target['shape']:
                        evidence.append({'layer': layer['Name'], 'direction': direction, **tensor})
        int8 = any('INT8' in row.get('Format/Datatype', '').upper() for row in evidence)
        state = 'confirmed_int8' if int8 else ('non_int8' if evidence else 'unresolved')
        boundaries.append({'tensor': target['tensor'], 'status': state, 'evidence': evidence})
    categories = Counter()
    for layer in layers:
        formats = [item.get('Format/Datatype', '') for item in layer.get('Inputs', []) + layer.get('Outputs', [])]
        categories[layer_category(formats)] += 1
    return {'layers': len(layers), 'visible_io_categories': dict(categories),
            'reported_weight_types': dict(Counter(layer['Weights']['Type'] for layer in layers if 'Weights' in layer and 'Type' in layer['Weights'])),
            'target_status_counts': dict(Counter(row['status'] for row in boundaries)),
            'target_boundaries': boundaries}


def inspector_difference(before, after):
    # 同名执行层才逐项比较；新增/删除融合名称单列，不能强行对齐为同一算子。
    left = {row['Name']: row for row in read_json(before)['Layers']}
    right = {row['Name']: row for row in read_json(after)['Layers']}
    changes = []
    for name in sorted(left.keys() & right.keys()):
        fields = {}
        for field in ['LayerType', 'Inputs', 'Outputs', 'TacticName', 'TacticValue', 'Weights', 'Bias', 'Activation', 'Precision']:
            if left[name].get(field) != right[name].get(field):
                fields[field] = {'before': left[name].get(field), 'after': right[name].get(field)}
        if fields:
            changes.append({'name': name, 'changes': fields})
    return {'same_name_layers': len(left.keys() & right.keys()),
            'added_layer_names': sorted(right.keys() - left.keys()),
            'removed_layer_names': sorted(left.keys() - right.keys()), 'changed_layers': changes}


def verify_sources():
    verify(read_json(OUT / 'input-lock.json'))
    configs = [read_json(OUT / mode / 'config.json') for mode in ['d1', 'd2']]
    stripped = []
    for config in configs:
        stripped.append({**config, 'ranges': [{key: value for key, value in row.items() if key != 'R'} for row in config['ranges']]})
    assert stripped[0] == stripped[1], 'D1/D2 differ beyond R'
    for mode in ['d1', 'd2']:
        folder = OUT / mode
        completion = read_json(folder / 'complete.json')
        verify_hashes(folder, completion['files'])
        assert digest(folder / 'model.engine') == completion['engine_sha256']
        assert digest(OUT / 'input-lock.json') == completion['input_lock_sha256']
        meta = read_json(folder / 'build-meta.json')
        assert meta['cache_reads'] > 0 and meta['cache_writes'] == 0 and meta['batch_requests'] == 0
        assert meta['config_sha256'] == digest(folder / 'config.json')
        assert meta['original_cache_sha256'] == digest(Path(configs[0]['cache']))
        audit = read_json(folder / 'range-application.json')
        assert audit['unique_tensor_count'] == len(audit['ranges']) == 128
        requested = {row['name']: row['R'] for row in read_json(folder / 'config.json')['ranges']}
        for row in audit['ranges']:
            assert row['set_success'] and row['readback_verified'] and not row['had_range']
            assert row['applied_max'] == float(np.float32(requested[row['name']]))
            assert row['applied_min'] == -row['applied_max']
    h0 = ROOT / 'validation/h0'
    complete = read_json(h0 / 'complete.json')
    verify_hashes(h0, complete['outputs_sha256'])
    assert complete['reference_sha256'] == digest(ROOT / 'configs/rtmdet_hand_reference.json')
    for mode, folder, filename in [
        ('fp32', 'h1-h2', 'rtmdet_hand_fp32.engine'),
        ('fp16', 'h1-h2', 'rtmdet_hand_fp16.engine'),
        ('entropy', 'h3-int8', 'rtmdet_hand_int8_fp16.engine'),
        ('minmax', 'h3-minmax', 'rtmdet_hand_int8_minmax_fp16.engine')
    ]:
        base = ROOT / 'validation' / folder
        marker = (mode + '-complete.json') if folder == 'h1-h2' else 'complete.json'
        completion = read_json(base / marker)
        verify_hashes(base, completion['outputs_sha256'])
        assert completion['engine_sha256'] == digest(ROOT / 'engines' / filename)
    return configs[0]['gate']


def main():
    gate = verify_sources()
    samples = read_json(ROOT / 'validation/h0/cases.json')['samples']
    assert len(samples) == 46
    folders = {
        'fp32': ROOT / 'validation/h1-h2/fp32-tensor',
        'fp16': ROOT / 'validation/h1-h2/fp16-tensor',
        'entropy': ROOT / 'validation/h3-int8/tensor',
        'minmax': ROOT / 'validation/h3-minmax/tensor',
        'd1': OUT / 'd1/tensor', 'd2': OUT / 'd2/tensor'
    }
    raw = {mode: [[], []] for mode in ['ort'] + list(folders)}
    pairs = [(mode, 'ort', mode) for mode in folders]
    pairs += [('d2_vs_' + mode, mode, 'd2') for mode in ['fp32', 'fp16', 'minmax']]
    pairs += [('d1_vs_entropy', 'entropy', 'd1'), ('d2_vs_d1', 'd1', 'd2')]
    records = {key: [] for key, _, _ in pairs}
    checks = {mode: {'input_max_abs': 0.0, 'dual_path_raw_max_abs': 0.0, 'cpp_decode_max_abs': 0.0} for mode in ['d1', 'd2']}
    review = OUT / 'review'
    review.mkdir(exist_ok=True)
    html = []
    for sample in samples:
        name = sample['id']
        golden = np.load(ROOT / 'validation/h0' / (name + '.npz'))
        arrays = {'ort': (golden['boxes'].reshape(-1, 4), golden['scores'].reshape(-1))}
        arrays.update({mode: load_raw(folder, name) for mode, folder in folders.items()})
        detections = {mode: postprocess(values[0], values[1], sample['ratio']) for mode, values in arrays.items()}
        assert np.array_equal(detections['ort'], golden['decoded'])
        for mode, values in arrays.items():
            for index in range(2):
                raw[mode][index].append(values[index])
        for mode in ['d1', 'd2']:
            expected = np.fromfile(sample['tensor'], dtype=np.float32)
            for path in ['tensor', 'image']:
                folder = OUT / mode / path
                actual = np.fromfile(folder / (name + '_input.bin'), dtype=np.float32)
                assert actual.shape == expected.shape and np.isfinite(actual).all()
                checks[mode]['input_max_abs'] = max(checks[mode]['input_max_abs'], float(np.abs(actual - expected).max()))
                actual_raw = load_raw(folder, name)
                for index in range(2):
                    checks[mode]['dual_path_raw_max_abs'] = max(checks[mode]['dual_path_raw_max_abs'], float(np.abs(actual_raw[index] - arrays[mode][index]).max()))
                cpp = read_cpp(folder / (name + '_detections.csv'))
                assert cpp.shape == detections[mode].shape
                error = float(np.abs(cpp - detections[mode]).max()) if len(cpp) else 0.0
                checks[mode]['cpp_decode_max_abs'] = max(checks[mode]['cpp_decode_max_abs'], error)
        for key, reference, actual in pairs:
            row = match(detections[reference], detections[actual], max(sample['width'], sample['height']))
            row['sample_id'] = name
            row['anchor_threshold_flips'] = int(np.count_nonzero((arrays[reference][1] > np.float32(.3)) != (arrays[actual][1] > np.float32(.3))))
            records[key].append(row)
        canvas = cv2.imread(sample['image'])
        panels = []
        for mode in ['ort', 'fp16', 'entropy', 'minmax', 'd1', 'd2']:
            image = canvas.copy()
            for box in detections[mode]:
                start = tuple(np.rint(box[:2]).astype(int))
                end = tuple(np.rint(box[2:4]).astype(int))
                cv2.rectangle(image, start, end, (40, 220, 80), 2)
                cv2.putText(image, f'{box[4]:.3f}', start, cv2.FONT_HERSHEY_SIMPLEX, .5, (40, 220, 80), 1)
            filename = name + '-' + mode + '.jpg'
            assert cv2.imwrite(str(review / filename), image)
            panels.append(f'<figure><figcaption>{mode.upper()}：{len(detections[mode])}框</figcaption><a href="{filename}"><img src="{filename}"></a></figure>')
        row = records['d2'][-1]
        html.append(f'<section><h2>{name}</h2><p>D2 vs ORT：missing={row["missing"]}, extra={row["extra"]}</p><div class="grid">' + ''.join(panels) + '</div></section>')
    for values in checks.values():
        assert values['input_max_abs'] == values['dual_path_raw_max_abs'] == 0
        assert values['cpp_decode_max_abs'] < 1e-6
    raw = {mode: [np.concatenate(values) for values in tensors] for mode, tensors in raw.items()}
    foreground = raw['ort'][1] > np.float32(.3)
    assert int(foreground.sum()) == 575
    summary = {}
    for key, reference, actual in pairs:
        row = summarize(records[key])
        row['matched'] = row['reference_boxes'] - row['missing']
        row['raw'] = {label: raw_error(raw[reference][index], raw[actual][index]) for index, label in enumerate(['boxes', 'scores'])}
        if reference == 'ort':
            row['gate_passed'] = (row['missing'] == gate['missing'] and row['extra'] == gate['extra'] and
                row['min_iou'] is not None and row['min_iou'] >= gate['min_iou'] and
                row['max_score_delta'] <= gate['max_score_delta'] and row['max_center_normalized'] <= gate['max_center_normalized'])
        summary[key] = row
    branches = {}
    for mode, values in raw.items():
        box = bbox_statistics(raw['ort'][0][foreground], values[0][foreground], 1.0)
        # 聚合数据采用模型320x320坐标；删除ratio=1产生的伪原图单位字段。
        box = {key: value for key, value in box.items() if 'source_px' not in key}
        branches[mode] = {'all_scores': score_statistics(values[1]), 'fixed_foreground_scores': magnitude(values[1][foreground]), 'fixed_foreground_boxes': box}
    targets = read_json(C2 / 'manifest.json')['targets']
    model = onnx.shape_inference.infer_shapes(onnx.load(str(ROOT / 'models/rtmdet_hand_pre_nms.onnx')))
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in list(model.graph.input) + list(model.graph.value_info) + list(model.graph.output)}
    layer_paths = {'entropy': ROOT / 'engines/rtmdet_hand_int8_fp16.engine.layers.json', 'd1': OUT / 'd1/layers.json', 'd2': OUT / 'd2/layers.json'}
    inspectors = {mode: inspector_summary(path, targets, shapes) for mode, path in layer_paths.items()}
    differences = {key: inspector_difference(layer_paths[reference], layer_paths[actual]) for key, reference, actual in pairs[-2:]}
    warnings = {mode: [line for line in (OUT / mode / 'build.log').read_text().splitlines() if any(word in line.lower() for word in ['subnormal', 'missing scale', 'not quantized', 'warning'])] for mode in ['d1', 'd2']}
    range_audits = {}
    for mode in ['d1', 'd2']:
        application = read_json(OUT / mode / 'range-application.json')
        range_audits[mode] = {
            'unique_tensor_count': application['unique_tensor_count'],
            'preexisting_range_count': sum(row['had_range'] for row in application['ranges']),
            'verified_count': sum(row['readback_verified'] for row in application['ranges']),
            'max_float32_radius_relative_rounding': max(abs(row['applied_max'] - row['requested_R']) / row['requested_R'] for row in application['ranges']),
            'application_sha256': digest(OUT / mode / 'range-application.json'),
            'config_sha256': digest(OUT / mode / 'config.json')
        }
    report = {'development_images': 46, 'fixed_ort_foreground_anchors': 575, 'validation_used': False,
              'configuration': {'workspace_mib': 2048, 'int8': True, 'fp16_fallback': True, 'tf32': False,
                                'input_shape': [1, 3, 320, 320], 'additional_outputs': False,
                                'original_calibration_images': 285, 'new_calibration_batches': 0},
              'range_application': range_audits,
              'gate': gate, 'checks': checks, 'summary': summary, 'branches': branches, 'per_image': records,
              'inspectors': inspectors, 'inspector_differences': differences, 'warnings': warnings,
              'build_meta': {mode: read_json(OUT / mode / 'build-meta.json') for mode in ['d1', 'd2']},
              'input_lock_sha256': digest(OUT / 'input-lock.json'), 'analysis_script_sha256': digest(Path(__file__).resolve()),
              'analysis_dependencies_sha256': {name: digest(ROOT / 'scripts' / name) for name in ['detector_reference.py', 'validate_int8.py', 'validate_stages.py', 'branch_metrics.py', 'network_range_inventory.py', 'run_range_intervention.py']},
              'meaning': 'Deployment consistency vs ORT, not GT accuracy. Inspector reports visible I/O, not all internal arithmetic or effective scales.'}
    write_json(ROOT / 'benchmarks/h3-range-intervention.json', report)
    (review / 'index.html').write_text('<!doctype html><meta charset="utf-8"><title>D1/D2 Range干预评审</title><style>body{font:16px system-ui;margin:24px;background:#f2f4f7}.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}figure{margin:0}img{width:100%}section{padding:16px;background:white;margin:20px 0}</style><h1>RTMDet Range干预：46张开发图</h1><p>固定score&gt;0.3，ORT作为参考，不是真实GT；人工评审待进行。原图可点击放大。最终Validation未使用。</p>' + ''.join(html))
    write_json(OUT / 'analysis-complete.json', {'report_sha256': digest(ROOT / 'benchmarks/h3-range-intervention.json'), 'review_files': {path.name: digest(path) for path in review.iterdir() if path.is_file()}})
    print(json.dumps({'summary': summary, 'checks': checks, 'inspector_counts': {key: value['target_status_counts'] for key, value in inspectors.items()}}, indent=2))


if __name__ == '__main__':
    main()
