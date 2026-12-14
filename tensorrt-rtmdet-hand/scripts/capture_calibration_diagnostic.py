# 抽取固定校准样本比较ORT/INT8；复用既有engine，不修改校准cache与正式验证记录。
import json
import subprocess
from collections import defaultdict
from pathlib import Path
import numpy as np
import onnxruntime as ort
from detector_reference import ROOT, digest, write_json
from validate_int8 import load_raw, verify_hashes

OUT = ROOT / 'validation/h3-branch-analysis'


def prepare():
    if OUT.exists():
        raise ValueError('诊断目录已存在，拒绝覆盖')
    h3 = ROOT / 'validation/h3-int8'
    complete = json.loads((h3 / 'complete.json').read_text())
    engine = ROOT / 'engines/rtmdet_hand_int8_fp16.engine'
    assert digest(engine) == complete['engine_sha256']
    verify_hashes(h3, complete['outputs_sha256'])
    contract = json.loads((ROOT / 'configs/rtmdet_hand_reference.json').read_text())
    model = ROOT / 'models/rtmdet_hand_pre_nms.onnx'
    assert digest(model) == contract['derived_sha256']
    rows = [json.loads(line) for line in (ROOT / 'datasets/calibration_set/manifest.jsonl').read_text().splitlines()]
    tensors = {t['sample_id']: t for t in json.loads((ROOT / 'datasets/calibration_set/tensor_manifest.json').read_text())}
    groups = defaultdict(list)
    for row in rows:
        groups[row['collection_group']].append(row)
    chosen = []
    for group, images in groups.items():
        for index in [0, len(images) // 2, len(images) - 1]:
            chosen.append((images[index], f'{group}: fixed index {index}/{len(images)}'))
    assert len(chosen) == 9
    OUT.mkdir()
    raw = OUT / 'calibration-ort'
    raw.mkdir()
    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = 2
    session = ort.InferenceSession(
        str(model),
        sess_options=session_options,
        providers=['CPUExecutionProvider']
    )
    cases = []
    for row, reason in chosen:
        tensor = tensors[row['sample_id']]
        path = ROOT / tensor['path']
        assert digest(path) == tensor['sha256']
        image = ROOT / row['path']
        assert digest(image) == row['sha256'] == tensor['source_sha256']
        value = np.fromfile(path, dtype=np.float32).reshape(1, 3, 320, 320)
        assert np.isfinite(value).all()
        boxes, scores = session.run(['1442', '1415'], {'input': value})
        assert boxes.shape == (1, 2100, 4) and scores.shape == (1, 2100, 1)
        assert np.isfinite(boxes).all() and np.isfinite(scores).all()
        np.savez(
            raw / (row['sample_id'] + '.npz'),
            boxes=boxes,
            scores=scores
        )
        cases.append({'id': row['sample_id'], 'image': str(image), 'tensor': str(path),
                      'width': row['width'], 'height': row['height'],
                      'ratio': min(320 / row['width'], 320 / row['height']), 'selection_reason': reason})
    write_json(OUT / 'calibration-cases.json', {'samples': cases})
    runner = ROOT.parent / 'build-shared/tensorrt-rtmdet-hand/rtmdet_offline'
    files = [engine, model, runner, ROOT / 'configs/rtmdet_hand_reference.json',
             ROOT / 'scripts/detector_reference.py', Path(__file__).resolve(), OUT / 'calibration-cases.json',
             ROOT / 'datasets/calibration_set/manifest.jsonl', ROOT / 'datasets/calibration_set/tensor_manifest.json']
    files += [p for case in cases for p in [Path(case['image']), Path(case['tensor'])]]
    files += list(raw.glob('*.npz'))
    write_json(OUT / 'input-lock.json', {str(p): digest(p) for p in files})
    print('Selected:', [sample['id'] for sample in cases], flush=True)


def run():
    if (OUT / 'calibration-complete.json').exists():
        raise ValueError('校准诊断已完成')
    lock = json.loads((OUT / 'input-lock.json').read_text())
    assert all(digest(Path(p)) == expected for p, expected in lock.items())
    engine = ROOT / 'engines/rtmdet_hand_int8_fp16.engine'
    runner = ROOT.parent / 'build-shared/tensorrt-rtmdet-hand/rtmdet_offline'
    with (OUT / 'calibration-infer.log').open('w') as log:
        subprocess.run(
            [str(runner), 'run', str(engine), str(OUT / 'calibration-cases.json'), 'tensor', str(OUT / 'calibration-int8')],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True
        )
    for case in json.loads((OUT / 'calibration-cases.json').read_text())['samples']:
        load_raw(OUT / 'calibration-int8', case['id'])
        actual = np.fromfile(OUT / 'calibration-int8' / (case['id'] + '_input.bin'), dtype=np.float32)
        expected = np.fromfile(case['tensor'], dtype=np.float32)
        assert np.array_equal(actual, expected)
    assert all(digest(Path(p)) == expected for p, expected in lock.items())
    write_json(OUT / 'calibration-complete.json', {
        'engine_sha256': digest(engine), 'input_lock_sha256': digest(OUT / 'input-lock.json'),
        'sample_count': 9, 'no_calibration_or_build_executed': True,
        'files_sha256': {str(p.relative_to(OUT)): digest(p) for p in OUT.rglob('*') if p.is_file()}
    })
    print('Calibration-sample inference complete; engine/cache unchanged', flush=True)


if __name__ == '__main__':
    import sys
    if len(sys.argv) != 2 or sys.argv[1] not in ['prepare', 'run']:
        raise SystemExit('Usage: capture_calibration_diagnostic.py prepare|run')
    prepare() if sys.argv[1] == 'prepare' else run()
