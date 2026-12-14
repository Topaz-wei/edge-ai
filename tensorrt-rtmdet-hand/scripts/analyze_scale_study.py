# H3.2-B：只读既有 ORT 激活和 ONNX 权重，以 calibration 选择 range，再固定评价 development。
import json
from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper
from detector_reference import ROOT, digest, write_json
from capture_range_activations import verify_lock
from scale_study_metrics import evaluate, choose_channels

SOURCE = ROOT / 'validation/h3-range'
OUT = ROOT / 'validation/h3-scale-study'
TENSORS = ['706', '702', '714', '710', '752']
PERCENTILES = [99, 99.5, 99.9, 99.95, 99.99, 99.999]


def candidates(data, entropy):
    channels = data.shape[1]
    absolute = np.abs(data)
    percentiles = np.percentile(absolute, PERCENTILES)
    maximum = float(absolute.max())
    channel_percentiles = np.percentile(absolute, PERCENTILES, axis=(0, 2, 3))
    channel_maximum = absolute.max(axis=(0, 2, 3))
    del absolute
    scalar = [('entropy', entropy)]
    scalar.extend((f'P{p}', float(r)) for p, r in zip(PERCENTILES, percentiles))
    scalar.append(('absmax', maximum))
    # 扫描范围由 calibration 决定；不声称在连续域中求得全局最优。
    scalar.extend((f'grid_{i:02d}', float(r)) for i, r in enumerate(np.geomspace(min(entropy, percentiles[0]) * .5, maximum, 32)))
    channel = [(f'channel_P{p}', r) for p, r in zip(PERCENTILES, channel_percentiles)]
    channel.append(('channel_absmax', channel_maximum))
    for i, fraction in enumerate(np.geomspace(.1, 1., 32)):
        channel.append((f'channel_grid_{i:02d}', channel_maximum * fraction))
    return [(name, np.full(channels, r)) for name, r in scalar], channel


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    verify_lock()
    identities = {'script': digest(Path(__file__)), 'metrics': digest(Path(__file__).with_name('scale_study_metrics.py'))}
    for split in ['calibration', 'development']:
        marker = SOURCE / f'{split}-complete.json'
        identities[str(marker)] = digest(marker)
        expected = json.loads(marker.read_text())['files']
        for tensor in TENSORS:
            path = SOURCE / split / f'{tensor}.npy'
            actual = digest(path)
            if expected[str(path)] != actual:
                raise ValueError(f'Activation identity changed: {path}')
            identities[str(path)] = actual
    source_report = SOURCE / '706-stats.json'
    # 使用已审核报告中的 cache scale；同时锁定报告和原始 cache。
    report_path = ROOT / 'benchmarks/h3-range.json'
    identities[str(report_path)] = digest(report_path)
    ranges = {row['tensor']: row for row in json.loads(report_path.read_text())['tensors']}
    lock_path = OUT / 'input-lock.json'
    if lock_path.exists() and json.loads(lock_path.read_text()) != identities:
        raise ValueError('Study identity changed; use a new experiment directory')
    write_json(lock_path, identities)
    results = []
    for tensor in TENSORS:
        destination = OUT / f'{tensor}.json'
        if destination.exists():
            row = json.loads(destination.read_text())
            if row['input_lock_sha256'] != digest(lock_path):
                raise ValueError('Resume identity mismatch')
            results.append(row)
            continue
        calibration = np.load(SOURCE / 'calibration' / f'{tensor}.npy', mmap_mode='r')
        development = np.load(SOURCE / 'development' / f'{tensor}.npy', mmap_mode='r')
        if calibration.shape[0] != 285 or development.shape[0] != 46:
            raise ValueError('Unexpected split sizes')
        scalar, channel = candidates(calibration, ranges[tensor]['scale'] * 127)
        records = []
        for name, r in scalar:
            metrics = evaluate(calibration, r)
            records.append({'name': name, 'ranges': r.tolist(), 'calibration': metrics})
        best = min(records, key=lambda item: item['calibration']['squared_error'])
        print(f'{tensor}: per-tensor best {best["name"]}, R={best["ranges"][0]:.6g}', flush=True)
        channel.append(('best_per_tensor', np.array(best['ranges'])))
        channel_records = []
        for name, r in channel:
            channel_records.append({'name': name, 'ranges': r.tolist(), 'calibration': evaluate(calibration, r)})
        oracle_ranges = choose_channels(
            [record['ranges'] for record in channel_records],
            [record['calibration'] for record in channel_records]
        )
        oracle = {'name': 'per_channel_candidate_oracle', 'ranges': oracle_ranges.tolist(), 'calibration': evaluate(calibration, oracle_ranges)}
        # 完成全部选择之后才计算 development；固定所有 per-tensor 候选用于画验证曲线。
        for record in records + [oracle]:
            record['development'] = evaluate(development, np.array(record['ranges']))
        row = {'tensor': tensor, 'label': ranges[tensor]['label'], 'input_lock_sha256': digest(lock_path),
               'candidates': records, 'best_name': best['name'], 'channel_candidates': channel_records, 'oracle': oracle}
        write_json(destination, row)
        results.append(row)
        print(f'{tensor}: complete', flush=True)
    model_path = ROOT / 'models/rtmdet_hand_pre_nms.onnx'
    model = onnx.load(str(model_path))
    weights = {item.name: numpy_helper.to_array(item) for item in model.graph.initializer}
    weight_results = []
    for node in model.graph.node:
        if node.name not in ['Conv_0', 'Conv_3', 'Conv_6', 'Conv_9', 'Conv_12']:
            continue
        weight = weights[node.input[1]]
        # 把输出通道移到 NCHW 的 C 轴，depthwise 同样以输出通道为单位。
        data = weight.reshape(1, weight.shape[0], 1, -1)
        r = np.abs(data).max(axis=(0, 2, 3)).astype(np.float64)
        weight_results.append({'node': node.name, 'initializer': node.input[1], 'shape': list(weight.shape),
                               'ranges': r.tolist(), 'metrics': evaluate(data, r)})
    if len(weight_results) != 5:
        raise ValueError('Missing weight nodes')
    write_json(OUT / 'results.json', {'input_lock_sha256': digest(lock_path), 'selection': 'calibration_only_finite_candidate_minimum_SSE',
                                   'exact_full_elements': True, 'calibration': 285, 'development': 46, 'validation_used': False,
                                   'model_sha256': digest(model_path), 'tensors': results, 'weights': weight_results})
    verify_lock()
    print('All analyses complete; source lock unchanged.', flush=True)


if __name__ == '__main__':
    main()
