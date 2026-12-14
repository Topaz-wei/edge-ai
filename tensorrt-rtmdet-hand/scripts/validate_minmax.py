# MinMax 开发集一致性：与ORT/FP32/FP16比较，检查双路径及C++后处理，保留全部缺失/额外框。
import json
from pathlib import Path
from collections import Counter
import cv2
import numpy as np
from detector_reference import ROOT, digest, write_json, postprocess
from validate_stages import match, raw_error, read_cpp

OUT = ROOT / 'validation/h3-minmax'
ENGINE = ROOT / 'engines/rtmdet_hand_int8_minmax_fp16.engine'


def verify_hashes(folder, entries):
    for name, expected in entries.items():
        if digest(folder / name) != expected:
            raise ValueError('Artifact hash mismatch: ' + name)


def load_raw(folder, name):
    boxes = np.fromfile(folder / (name + '_boxes.bin'), dtype=np.float32)
    scores = np.fromfile(folder / (name + '_scores.bin'), dtype=np.float32)
    assert boxes.size == 8400 and scores.size == 2100
    assert np.isfinite(boxes).all() and np.isfinite(scores).all()
    return boxes.reshape(2100, 4), scores


def layer_category(formats):
    # TensorRT 8.5实际使用Int8拼写，不能按全大写字符串漏计量化层。
    kinds = {kind for kind in ['INT8', 'FP16', 'FP32'] if any(kind in fmt.upper() for fmt in formats)}
    return '+'.join(sorted(kinds)) or 'other'


def summarize(records):
    matches = [value for row in records for value in row['matched']]
    total = sum(row['reference_count'] for row in records)
    return {'reference_boxes': total, 'actual_boxes': sum(row['actual_count'] for row in records),
            'matched_hand_rate': len(matches) / total if total else None,
            'missing': sum(row['missing'] for row in records), 'extra': sum(row['extra'] for row in records),
            'min_iou': min((row['iou'] for row in matches), default=None),
            'max_center_px': max((row['center_px'] for row in matches), default=None),
            'max_center_normalized': max((row['center_normalized'] for row in matches), default=None),
            'max_score_delta': max((abs(row['score_delta']) for row in matches), default=None),
            'anchor_threshold_flips': sum(row['anchor_threshold_flips'] for row in records)}


def main():
    completion = json.loads((OUT / 'complete.json').read_text())
    assert completion['engine_sha256'] == digest(ENGINE)
    assert completion['consumed'] == 285 and completion['development_images'] == 46
    assert completion['inspector_sha256'] == digest(Path(str(ENGINE) + '.layers.json'))
    assert completion['input_lock_sha256'] == digest(OUT / 'input-lock.json')
    verify_hashes(OUT, completion['outputs_sha256'])
    cache_path = OUT / 'rtmdet_hand_int8.cache'
    cache_meta = json.loads(Path(str(cache_path) + '.meta.json').read_text())
    assert cache_meta['engine_sha256'] == completion['engine_sha256'] == digest(ENGINE)
    assert cache_meta['cache_sha256'] == completion['cache_sha256'] == digest(cache_path)
    assert cache_meta['audit_sha256'] == digest(OUT / 'audit.json')
    assert cache_meta['config_sha256'] == digest(ROOT / 'configs/rtmdet_hand_int8_minmax.json')
    assert cache_meta['onnx_sha256'] == digest(ROOT / 'models/rtmdet_hand_pre_nms.onnx')
    assert cache_meta['consumed'] == 285 and cache_meta['cache_reused'] == 0
    assert cache_meta['fp16_fallback'] == 1
    lock = json.loads((OUT / 'input-lock.json').read_text())
    for filename, expected in lock.items():
        assert digest(Path(filename)) == expected, filename
    cases_path = ROOT / 'validation/h0/cases.json'
    samples = json.loads(cases_path.read_text())['samples']
    assert len(samples) == 46
    h0 = json.loads((ROOT / 'validation/h0/complete.json').read_text())
    assert h0['reference_sha256'] == digest(ROOT / 'configs/rtmdet_hand_reference.json')
    verify_hashes(ROOT / 'validation/h0', h0['outputs_sha256'])
    baseline = ROOT / 'validation/h1-h2'
    hashes = {'int8': digest(ENGINE)}
    for precision in ['fp32', 'fp16']:
        stored = json.loads((baseline / (precision + '-complete.json')).read_text())
        hashes[precision] = digest(ROOT / f'engines/rtmdet_hand_{precision}.engine')
        assert hashes[precision] == stored['engine_sha256']
        assert stored['input_lock_sha256'] == digest(baseline / 'input-lock.json')
        verify_hashes(baseline, stored['outputs_sha256'])
    old_lock = json.loads((baseline / 'input-lock.json').read_text())
    assert old_lock[str(cases_path)] == digest(cases_path)
    raw = {name: [[], []] for name in ['ort', 'fp32', 'fp16', 'int8']}
    comparisons = {name: [] for name in ['ort', 'fp32', 'fp16']}
    checks = {'input_max_abs': 0.0, 'dual_path_raw_max_abs': 0.0, 'cpp_decode_max_abs': 0.0}
    review = OUT / 'review'
    review.mkdir(exist_ok=True)
    html = []
    for sample in samples:
        name = sample['id']
        reference = np.load(ROOT / 'validation/h0' / (name + '.npz'))
        arrays = {'ort': (reference['boxes'].reshape(-1, 4), reference['scores'].reshape(-1))}
        for precision in ['fp32', 'fp16']:
            arrays[precision] = load_raw(baseline / (precision + '-tensor'), name)
        arrays['int8'] = load_raw(OUT / 'tensor', name)
        image_raw = load_raw(OUT / 'image', name)
        expected_input = np.fromfile(sample['tensor'], dtype=np.float32)
        assert expected_input.size == 307200 and np.isfinite(expected_input).all()
        for path in ['tensor', 'image']:
            actual = np.fromfile(OUT / path / (name + '_input.bin'), dtype=np.float32)
            assert actual.shape == expected_input.shape and np.isfinite(actual).all()
            checks['input_max_abs'] = max(checks['input_max_abs'], float(np.abs(actual - expected_input).max()))
        for index in range(2):
            checks['dual_path_raw_max_abs'] = max(checks['dual_path_raw_max_abs'], float(np.abs(image_raw[index] - arrays['int8'][index]).max()))
        detections = {}
        for precision, values in arrays.items():
            assert np.isfinite(values[0]).all() and np.isfinite(values[1]).all()
            for index in range(2):
                raw[precision][index].append(values[index])
            detections[precision] = postprocess(values[0], values[1], sample['ratio'])
        assert np.array_equal(detections['ort'], reference['decoded'])
        for path in ['tensor', 'image']:
            cpp = read_cpp(OUT / path / (name + '_detections.csv'))
            assert cpp.shape == detections['int8'].shape
            error = float(np.abs(cpp - detections['int8']).max()) if len(cpp) else 0.0
            checks['cpp_decode_max_abs'] = max(checks['cpp_decode_max_abs'], error)
        for precision in comparisons:
            result = match(detections[precision], detections['int8'], max(sample['width'], sample['height']))
            result['sample_id'] = name
            result['anchor_threshold_flips'] = int(np.count_nonzero((arrays[precision][1] > np.float32(0.3)) != (arrays['int8'][1] > np.float32(0.3))))
            comparisons[precision].append(result)
        canvas = cv2.imread(sample['image'])
        panels = []
        for precision, color in [('ort', (255, 180, 0)), ('fp32', (0, 210, 0)), ('fp16', (0, 120, 255)), ('int8', (220, 50, 200))]:
            image = canvas.copy()
            for index, row in enumerate(detections[precision]):
                cv2.rectangle(image, tuple(np.rint(row[:2]).astype(int)), tuple(np.rint(row[2:4]).astype(int)), color, 2)
                cv2.putText(image, f'{index}: {row[4]:.3f}', tuple(np.rint(row[:2]).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            filename = name + '-' + precision + '.jpg'
            assert cv2.imwrite(str(review / filename), image)
            panels.append(f'<figure><figcaption>{precision.upper()} {len(detections[precision])} 框</figcaption><a href="{filename}"><img src="{filename}"></a></figure>')
        result = comparisons['ort'][-1]
        minimum = min((row['iou'] for row in result['matched']), default=0)
        html.append(f'<section><h2>{name}</h2><p>INT8相对ORT：missing={result["missing"]}, extra={result["extra"]}，匹配最小IoU={minimum:.4f}</p><div class="grid">' + ''.join(panels) + '</div></section>')
    assert checks['input_max_abs'] == 0 and checks['dual_path_raw_max_abs'] == 0 and checks['cpp_decode_max_abs'] < 1e-6
    summary = {}
    for precision, rows in comparisons.items():
        summary[precision] = summarize(rows)
        summary[precision]['raw'] = {
            name: raw_error(np.concatenate(raw[precision][index]), np.concatenate(raw['int8'][index]))
            for index, name in enumerate(['boxes', 'scores'])
        }
    config = json.loads((ROOT / 'configs/rtmdet_hand_int8_minmax.json').read_text())
    gate = config['gate']
    stats = summary['ort']
    passed = (stats['missing'] == gate['missing'] and stats['extra'] == gate['extra'] and
              stats['min_iou'] is not None and stats['min_iou'] >= gate['min_iou'] and
              stats['max_score_delta'] <= gate['max_score_delta'] and stats['max_center_normalized'] <= gate['max_center_normalized'])
    layer_path = Path(str(ENGINE) + '.layers.json')
    layers = json.loads(layer_path.read_text())['Layers']
    layer_details = []
    counts = Counter()
    for layer in layers:
        formats = [value.get('Format/Datatype', '') for value in layer.get('Inputs', []) + layer.get('Outputs', [])]
        label = layer_category(formats)
        counts[label] += 1
        layer_details.append({'name': layer['Name'], 'io_formats': formats, 'category': label})
    int8_present = any('INT8' in key for key in counts)
    assert int8_present, 'No INT8 tensor formats in inspector; cannot claim INT8 execution'
    meta = json.loads((OUT / 'rtmdet_hand_int8.cache.meta.json').read_text())
    warnings = [line for line in (OUT / 'build.log').read_text().splitlines()
                if any(word in line.lower() for word in ['warning', 'subnormal', 'missing scale', 'not quantized', 'int64 weights'])]
    report = {'engine_sha256': hashes, 'cache': meta, 'config': config, 'checks': checks,
              'summary_vs': summary, 'gate_passed': passed, 'development_images': 46,
              'per_image_vs': comparisons, 'inspector': {'layers': len(layers), 'io_format_counts': dict(counts), 'details': layer_details},
              'build_warnings': warnings, 'validation_used': False, 'manual_visual_acceptance': 'pending',
              'score_range': {'min': float(np.concatenate(raw['int8'][1]).min()),
                              'max': float(np.concatenate(raw['int8'][1]).max())},
              'meaning': 'Deployment consistency, not GT accuracy. Inspector categories describe visible I/O formats, not all internal arithmetic.',
              'input_lock_sha256': digest(OUT / 'input-lock.json'), 'complete_sha256': digest(OUT / 'complete.json'),
              'analysis_script_sha256': digest(Path(__file__).resolve())}
    write_json(ROOT / 'benchmarks/h3-minmax.json', report)
    (review / 'index.html').write_text('''<!doctype html><meta charset="utf-8"><title>RTMDet INT8对照</title>
<style>body{font:16px system-ui;margin:24px;background:#f0f4f8}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}figure{margin:0}img{max-width:100%}section{padding:16px;background:white;margin:20px 0}@media(max-width:1000px){.grid{grid-template-columns:repeat(2,1fr)}}</style>
<h1>RTMDet：ORT / FP32 / FP16 / INT8 MinMax（FP16 fallback）</h1><p>全部46张开发图，score&gt;0.3。未人工修框。缺失/额外均相对ORT，不是真实GT。点击查看原图大小。</p>''' + ''.join(html))
    write_json(review / 'manifest.json', {'report_sha256': digest(ROOT / 'benchmarks/h3-minmax.json'),
        'outputs_sha256': {p.name: digest(p) for p in review.iterdir() if p.is_file() and p.name != 'manifest.json'}})
    print(json.dumps({'gate_passed': passed, 'checks': checks, 'summary_vs': summary, 'layer_io_counts': dict(counts)}, indent=2))


if __name__ == '__main__':
    main()
