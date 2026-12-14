# 发布 Scale Study 前验证 capture 来源链，阻止旧激活与重建来源锁混用。
import json
from pathlib import Path
from detector_reference import ROOT, digest, write_json
from capture_range_activations import verify_lock


def validate_capture_links(source_sha256, markers):
    for marker in markers:
        if marker['input_lock_sha256'] != source_sha256:
            raise ValueError('Capture marker does not match source input lock')


def audit():
    source = ROOT / 'validation/h3-range'
    output = ROOT / 'validation/h3-scale-study'
    source_sha = digest(source / 'input-lock.json')
    markers = [json.loads((source / f'{split}-complete.json').read_text()) for split in ['calibration', 'development']]
    validate_capture_links(source_sha, markers)
    verify_lock()
    lock = json.loads((output / 'input-lock.json').read_text())
    for key, expected in lock.items():
        if key == 'script':
            path = Path(__file__).with_name('analyze_scale_study.py')
        elif key == 'metrics':
            path = Path(__file__).with_name('scale_study_metrics.py')
        else:
            path = Path(key)
        if digest(path) != expected:
            raise ValueError(f'Study source changed: {path}')
    results = json.loads((output / 'results.json').read_text())
    if results['input_lock_sha256'] != digest(output / 'input-lock.json'):
        raise ValueError('Results identity mismatch')
    for row in results['tensors']:
        if row['input_lock_sha256'] != results['input_lock_sha256']:
            raise ValueError('Tensor identity mismatch')
        best = min(row['candidates'], key=lambda candidate: candidate['calibration']['squared_error'])
        if best['name'] != row['best_name']:
            raise ValueError('Selection is not calibration minimum')
        if row['oracle']['calibration']['squared_error'] > best['calibration']['squared_error'] * (1 + 1e-12):
            raise ValueError('Oracle worse than included per-tensor candidate')
    write_json(output / 'source-audit.json', {
        'source_input_lock_sha256': source_sha,
        'study_input_lock_sha256': results['input_lock_sha256'],
        'results_sha256': digest(output / 'results.json'),
        'audit_script_sha256': digest(Path(__file__)),
        'capture_links_verified': True,
        'source_identities_verified': True,
    })
