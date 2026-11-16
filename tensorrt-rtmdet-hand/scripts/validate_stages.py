# 比较ORT/TRT检测结果；IoU一对一匹配，保留漏框、多框和阈值翻转，生成全开发集评审页。
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from detector_reference import ROOT, digest, write_json, postprocess, iou


def raw_error(reference, actual):
    delta = actual.astype(np.float64) - reference.astype(np.float64)
    assert np.isfinite(delta).all()
    return {'mae': float(np.abs(delta).mean()), 'rmse': float(np.sqrt(np.square(delta).mean())),
            'max_abs': float(np.abs(delta).max())}


def match(reference, actual, longest_side):
    matrix = np.array([iou(row[:4], actual[:, :4]) for row in reference]).reshape(len(reference), len(actual))
    pairs = []
    if len(reference) and len(actual):
        # 优先最大化IoU>=0.5的匹配数量，再最大化这些匹配的IoU总和。
        cost = np.where(matrix >= 0.5, -1000.0 - matrix, 0.0)
        rows, cols = linear_sum_assignment(cost)
        pairs = [(int(r), int(c)) for r, c in zip(rows, cols) if matrix[r, c] >= 0.5]
    details = []
    for r, c in pairs:
        a, b = reference[r], actual[c]
        center = float(np.linalg.norm((a[:2] + a[2:4] - b[:2] - b[2:4]) / 2))
        details.append({'reference_index': r, 'actual_index': c, 'iou': float(matrix[r, c]),
                        'center_px': center, 'center_normalized': center / longest_side,
                        'width_delta_px': float((b[2] - b[0]) - (a[2] - a[0])),
                        'height_delta_px': float((b[3] - b[1]) - (a[3] - a[1])),
                        'score_delta': float(b[4] - a[4])})
    return {'reference_count': len(reference), 'actual_count': len(actual),
            'missing': len(reference) - len(pairs), 'extra': len(actual) - len(pairs), 'matched': details}


def read_cpp(path):
    if path.stat().st_size == 0:
        return np.empty((0, 5))
    value = np.loadtxt(path, delimiter=',').reshape(-1, 5)
    if not np.isfinite(value).all():
        raise ValueError('Nonfinite C++ detections')
    return value


def main():
    run = ROOT / 'validation/h1-h2'
    review = run / 'review'
    review.mkdir(exist_ok=True)
    cases_path = ROOT / 'validation/h0/cases.json'
    samples = json.loads(cases_path.read_text())['samples']
    contract = json.loads((ROOT / 'configs/rtmdet_hand_reference.json').read_text())
    assert digest(ROOT / 'models/rtmdet_hand.onnx') == contract['source_sha256']
    assert digest(ROOT / 'models/rtmdet_hand_pre_nms.onnx') == contract['derived_sha256']
    assert digest(ROOT / 'scripts/detector_reference.py') == contract['implementation_sha256']
    h0 = ROOT / 'validation/h0'
    h0_complete = json.loads((h0 / 'complete.json').read_text())
    assert h0_complete['reference_sha256'] == digest(ROOT / 'configs/rtmdet_hand_reference.json')
    for name, sha in h0_complete['outputs_sha256'].items():
        assert digest(h0 / name) == sha, name
    lock = json.loads((run / 'input-lock.json').read_text())
    assert all(digest(Path(path)) == sha for path, sha in lock.items())
    engines = {}
    for mode in ['fp32', 'fp16']:
        completion = json.loads((run / f'{mode}-complete.json').read_text())
        engine = ROOT / f'engines/rtmdet_hand_{mode}.engine'
        assert digest(engine) == completion['engine_sha256']
        assert digest(run / 'input-lock.json') == completion['input_lock_sha256']
        for name, sha in completion['outputs_sha256'].items():
            assert digest(run / name) == sha, name
        engines[mode] = completion['engine_sha256']
    all_raw = {key: [[], []] for key in ['ort', 'fp32', 'fp16']}
    comparisons = {'fp32': [], 'fp16': [], 'fp16_vs_fp32': []}
    numerical = {'preprocess_max_abs': 0.0, 'dual_path_output_max_abs': 0.0, 'cpp_decode_max_abs': 0.0}
    panels = []
    for sample in samples:
        name = sample['id']
        golden = np.load(ROOT / 'validation/h0' / (name + '.npz'))
        all_raw['ort'][0].append(golden['boxes'].reshape(-1, 4))
        all_raw['ort'][1].append(golden['scores'].reshape(-1))
        decoded = {'ort': golden['decoded']}
        scores_by_mode = {'ort': golden['scores'].reshape(-1)}
        input_reference = np.fromfile(sample['tensor'], dtype=np.float32)
        assert input_reference.size == 307200 and np.isfinite(input_reference).all()
        for mode in ['fp32', 'fp16']:
            folder = run / (mode + '-tensor')
            image_folder = run / (mode + '-image')
            input_cpp = np.fromfile(image_folder / (name + '_input.bin'), dtype=np.float32)
            assert input_cpp.shape == input_reference.shape and np.isfinite(input_cpp).all()
            tensor_input = np.fromfile(folder / (name + '_input.bin'), dtype=np.float32)
            assert np.array_equal(tensor_input, input_reference)
            numerical['preprocess_max_abs'] = max(numerical['preprocess_max_abs'], float(np.abs(input_cpp - input_reference).max()))
            raw = []
            for index, tensor in enumerate(['boxes', 'scores']):
                value = np.fromfile(folder / f'{name}_{tensor}.bin', dtype=np.float32)
                image_value = np.fromfile(image_folder / f'{name}_{tensor}.bin', dtype=np.float32)
                assert value.shape == image_value.shape and np.isfinite(image_value).all()
                assert np.isfinite(value).all()
                numerical['dual_path_output_max_abs'] = max(numerical['dual_path_output_max_abs'], float(np.abs(value - image_value).max()))
                value = value.reshape(-1, 4) if index == 0 else value
                assert value.size == (8400 if index == 0 else 2100)
                assert np.isfinite(value).all()
                raw.append(value)
                all_raw[mode][index].append(value)
            decoded[mode] = postprocess(raw[0], raw[1], sample['ratio'])
            scores_by_mode[mode] = raw[1]
            cpp = read_cpp(folder / f'{name}_detections.csv')
            image_cpp = read_cpp(image_folder / f'{name}_detections.csv')
            assert cpp.shape == decoded[mode].shape and image_cpp.shape == cpp.shape
            for value in [cpp, image_cpp]:
                diff = float(np.abs(value - decoded[mode]).max()) if len(value) else 0.0
                numerical['cpp_decode_max_abs'] = max(numerical['cpp_decode_max_abs'], diff)
        for key, baseline, actual in [('fp32', 'ort', 'fp32'), ('fp16', 'ort', 'fp16'), ('fp16_vs_fp32', 'fp32', 'fp16')]:
            result = match(decoded[baseline], decoded[actual], max(sample['width'], sample['height']))
            result['sample_id'] = name
            result['anchor_threshold_flips'] = int(np.count_nonzero((scores_by_mode[baseline] > np.float32(0.3)) != (scores_by_mode[actual] > np.float32(0.3))))
            comparisons[key].append(result)
        figures = []
        image = cv2.imread(sample['image'])
        for mode, color in [('ort', (255, 180, 0)), ('fp32', (0, 210, 0)), ('fp16', (0, 120, 255))]:
            canvas = image.copy()
            for index, row in enumerate(decoded[mode]):
                cv2.rectangle(canvas, tuple(np.rint(row[:2]).astype(int)), tuple(np.rint(row[2:4]).astype(int)), color, 2)
                cv2.putText(canvas, f'{index}: {row[4]:.3f}', tuple(np.rint(row[:2]).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            filename = name + '-' + mode + '.jpg'
            assert cv2.imwrite(str(review / filename), canvas)
            figures.append(f'<figure><figcaption>{mode.upper()}：{len(decoded[mode])} 框</figcaption><a href="{filename}"><img src="{filename}"></a></figure>')
        row = comparisons['fp16'][-1]
        panels.append(f'<section><h2>{name}</h2><p>FP16相对ORT：missing={row["missing"]}, extra={row["extra"]}</p><div class="grid">' + ''.join(figures) + '</div></section>')
    summary = {}
    for mode, records in comparisons.items():
        matched = [item for row in records for item in row['matched']]
        summary[mode] = {'reference_boxes': sum(row['reference_count'] for row in records),
                         'actual_boxes': sum(row['actual_count'] for row in records),
                         'missing': sum(row['missing'] for row in records), 'extra': sum(row['extra'] for row in records),
                         'matched_hand_rate': len(matched) / sum(row['reference_count'] for row in records),
                         'min_iou': min(row['iou'] for row in matched),
                         'max_center_px': max(row['center_px'] for row in matched),
                         'max_center_normalized': max(row['center_normalized'] for row in matched),
                         'max_score_delta': max(abs(row['score_delta']) for row in matched),
                         'anchor_threshold_flips': sum(row['anchor_threshold_flips'] for row in records)}
        baseline = 'fp32' if mode == 'fp16_vs_fp32' else 'ort'
        actual = 'fp16' if mode == 'fp16_vs_fp32' else mode
        summary[mode]['raw'] = {tensor: raw_error(np.concatenate(all_raw[baseline][index]), np.concatenate(all_raw[actual][index]))
                                for index, tensor in enumerate(['boxes', 'scores'])}
        if mode in contract['gates']:
            gate = contract['gates'][mode]
            value = summary[mode]
            value['gate_passed'] = (value['missing'] == 0 and value['extra'] == 0 and value['min_iou'] >= gate['min_iou'] and
                                    value['max_score_delta'] <= gate['max_score_delta'] and
                                    value['max_center_normalized'] <= gate.get('max_center_normalized', 1.0))
    assert numerical['preprocess_max_abs'] == 0
    assert numerical['dual_path_output_max_abs'] == 0
    assert numerical['cpp_decode_max_abs'] < 1e-6
    report = {'engine_sha256': engines, 'reference_sha256': digest(ROOT / 'configs/rtmdet_hand_reference.json'),
              'development_images': len(samples), 'validation_used': False, 'numerical': numerical,
              'summary': summary, 'per_image': comparisons, 'gates': contract['gates'],
              'meaning': 'Deployment consistency vs ORT, not ground-truth recall/precision/AP.',
              'matching': 'One-to-one maximum-cardinality IoU>=0.5 matching, maximize IoU among ties.',
              'threshold_flips': 'Same-anchor scores crossing 0.3 before NMS; distinct from missing/extra final boxes.'}
    write_json(ROOT / 'benchmarks/h1-h2-consistency.json', report)
    (review / 'index.html').write_text('''<!doctype html><meta charset="utf-8"><title>RTMDet开发集对照</title>
<style>body{font:16px system-ui;margin:24px;background:#f0f4f8}.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}figure{margin:0}img{max-width:100%}section{background:white;padding:16px;margin:20px 0}</style>
<h1>RTMDet-Hand：ORT / TRT FP32 / TRT FP16</h1><p>全部46张开发图，score&gt;0.3。蓝ORT、绿FP32、橙FP16。ORT是数值参考，不是人工真值；可点击查看原图尺寸。无最终validation。</p>''' + ''.join(panels))
    write_json(review / 'manifest.json', {'engine_sha256': engines,
        'report_sha256': digest(ROOT / 'benchmarks/h1-h2-consistency.json'),
        'outputs_sha256': {p.name: digest(p) for p in review.iterdir() if p.is_file() and p.name != 'manifest.json'}})
    print(json.dumps({'numerical': numerical, 'summary': summary}, indent=2))


if __name__ == '__main__':
    main()
