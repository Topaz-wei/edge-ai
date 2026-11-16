# 检查RTMDet校准张量和来源隔离，产生供C++读取的固定顺序审计清单。
import json
from pathlib import Path
import numpy as np
from detector_reference import ROOT, digest


def validate_tensor(path, expected_sha):
    if path.stat().st_size != 3 * 320 * 320 * 4:
        raise ValueError('Wrong calibration tensor byte count: ' + str(path))
    if digest(path) != expected_sha:
        raise ValueError('Calibration tensor hash mismatch: ' + str(path))
    values = np.fromfile(path, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite calibration tensor: ' + str(path))


def audit():
    contract_path = ROOT / 'configs/rtmdet_hand_reference.json'
    contract = json.loads(contract_path.read_text())
    for path, key in [('models/rtmdet_hand.onnx', 'source_sha256'),
                      ('models/rtmdet_hand_pre_nms.onnx', 'derived_sha256'),
                      ('scripts/detector_reference.py', 'implementation_sha256')]:
        if digest(ROOT / path) != contract[key]:
            raise ValueError('Frozen reference changed: ' + path)
    all_ids = set()
    all_hashes = set()
    calibration = None
    source_files = [contract_path, ROOT / 'models/rtmdet_hand.onnx', ROOT / 'models/rtmdet_hand_pre_nms.onnx',
                    ROOT / 'scripts/detector_reference.py', ROOT / 'configs/rtmdet_hand_int8.json',
                    ROOT / 'datasets/split.json']
    split_ids = json.loads((ROOT / 'datasets/split.json').read_text())['splits']
    for name, count in [('calibration', 285), ('development', 46), ('validation', 258)]:
        manifest = ROOT / f'datasets/{name}_set/manifest.jsonl'
        order = ROOT / f'datasets/{name}_set/image_order.txt'
        rows = [json.loads(line) for line in manifest.read_text().splitlines()]
        assert len(rows) == count
        assert [row['image_id'] for row in rows] == split_ids[name]
        assert [row['path'] for row in rows] == order.read_text().splitlines()
        for row in rows:
            assert row['split'] == name
            assert row['image_id'] not in all_ids and row['sha256'] not in all_hashes
            all_ids.add(row['image_id'])
            all_hashes.add(row['sha256'])
        source_files += [manifest, order]
        if name == 'calibration':
            calibration = rows
    tensor_manifest = ROOT / 'datasets/calibration_set/tensor_manifest.json'
    tensors = json.loads(tensor_manifest.read_text())
    assert len(tensors) == 285
    assert [t['sample_id'] for t in tensors] == [row['sample_id'] for row in calibration]
    entries = []
    tensor_hashes = set()
    for tensor, image in zip(tensors, calibration):
        assert tensor['shape'] == [1, 3, 320, 320] and tensor['dtype'] == 'float32'
        assert tensor['source_sha256'] == image['sha256']
        path = ROOT / tensor['path']
        assert path.resolve().parent == (ROOT / 'datasets/calibration_set/tensors').resolve()
        assert path.stem == tensor['sample_id']
        validate_tensor(path, tensor['sha256'])
        assert tensor['sha256'] not in tensor_hashes
        tensor_hashes.add(tensor['sha256'])
        assert digest(ROOT / image['path']) == image['sha256']
        entries.append({'id': tensor['sample_id'], 'path': str(path), 'sha256': tensor['sha256']})
        source_files += [path, ROOT / image['path']]
    dev_tensors = json.loads((ROOT / 'datasets/development_set/tensor_manifest.json').read_text())
    assert not tensor_hashes.intersection(t['sha256'] for t in dev_tensors)
    source_files += [tensor_manifest, ROOT / 'datasets/development_set/tensor_manifest.json']
    return {'count': 285, 'shape': [1, 3, 320, 320], 'dtype': 'float32', 'samples': entries,
            'source_sha256': {str(path): digest(path) for path in source_files},
            'onnx_path': str(ROOT / 'models/rtmdet_hand_pre_nms.onnx'),
            'onnx_sha256': contract['derived_sha256'], 'reference_sha256': digest(contract_path),
            'development_and_validation_excluded': True,
            'calibration_order': 'calibration_set/tensor_manifest.json order, aligned with image_order.txt'}
