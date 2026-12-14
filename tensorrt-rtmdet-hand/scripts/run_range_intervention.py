# D1/D2来源冻结、独立C++构建与双路径推理；D2只替换同一清单的范围值。
import json
import subprocess
import sys
from pathlib import Path
from detector_reference import ROOT, digest, write_json
from audit_int8 import audit

OUT = ROOT / 'experiments/h3_2_d_range_intervention'
C2 = ROOT / 'experiments/h3_2_c2_range_audit'
BUILDER = ROOT.parent / 'build-range/tensorrt-rtmdet-hand/rtmdet_range_intervention'
RUNNER = ROOT.parent / 'build-shared/tensorrt-rtmdet-hand/rtmdet_offline'
CASES = ROOT / 'validation/h0/cases.json'


def verify(lock):
    for filename, expected in lock.items():
        if digest(Path(filename)) != expected:
            raise ValueError('Source identity changed: ' + filename)


def prepare():
    if (OUT / 'input-lock.json').exists():
        raise ValueError('Already prepared')
    identity = audit()
    write_json(OUT / 'calibration-audit.json', identity)
    c2 = json.loads((C2 / 'manifest.json').read_text())
    verify(c2['sources'])
    selected = json.loads((C2 / 'sweep/selected_ranges.json').read_text())
    complete = json.loads((C2 / 'complete.json').read_text())
    if digest(C2 / 'sweep/selected_ranges.json') != complete['selected_ranges_sha256'] or selected['source_manifest_sha256'] != digest(C2 / 'manifest.json'):
        raise ValueError('C2 identity mismatch')
    targets = c2['targets']
    if len(targets) != 128 or set(selected['ranges']) != {item['tensor'] for item in targets}:
        raise ValueError('Invalid range target set')
    # 历史Builder源码有授权扩展，用改动前归档核验旧哈希；不重写历史锁。
    historical = json.loads((ROOT / 'validation/h3-int8/input-lock.json').read_text())
    historical_checks = []
    for filename, expected in historical.items():
        path = Path(filename)
        actual_path = OUT / 'source_before/builder.cpp' if path == ROOT.parent / 'trt-runtime/src/builder.cpp' else path
        if digest(actual_path) != expected:
            raise ValueError('Historical H3 identity mismatch: ' + filename)
        historical_checks.append({'original_path': filename, 'verified_path': str(actual_path), 'sha256': expected})
    write_json(OUT / 'historical-source-check.json', historical_checks)
    sources = [BUILDER, RUNNER, CASES, Path(__file__), ROOT / 'apps/build_range_intervention.cpp',
               ROOT.parent / 'trt-runtime/src/builder.cpp', ROOT.parent / 'trt-runtime/include/edge/trt/builder.hpp',
               OUT / 'source_before/builder.cpp', OUT / 'source_before/builder.hpp', OUT / 'calibration-audit.json',
               OUT / 'historical-source-check.json', C2 / 'manifest.json', C2 / 'sweep/selected_ranges.json', C2 / 'complete.json']
    base = {'onnx': str(ROOT / 'models/rtmdet_hand_pre_nms.onnx'), 'cache': str(ROOT / 'validation/h3-int8/rtmdet_hand_int8.cache'),
            'workspace_mib': 2048, 'tf32': False, 'fp16_fallback': True, 'precision': 'int8',
            'inference_shape': [1, 3, 320, 320], 'calibration_algorithm': 'IInt8EntropyCalibrator2', 'cache_policy': 'original_cache_only',
            'calibration_source_count': 285, 'expected_consumed_batches': 0,
            'gate': json.loads((ROOT / 'configs/rtmdet_hand_int8.json').read_text())['gate']}
    base['onnx_sha256'] = digest(Path(base['onnx']))
    base['cache_sha256'] = digest(Path(base['cache']))
    for mode in ['d1', 'd2']:
        config = dict(base)
        config['ranges'] = [{'name': item['tensor'], 'shape': item['shape'],
                             'R': item['entropy_scale']*127 if mode == 'd1' else selected['ranges'][item['tensor']]['R']} for item in targets]
        (OUT / mode).mkdir(exist_ok=False)
        path = OUT / mode / 'config.json'
        write_json(path, config)
        sources.append(path)
    for folder in ['h0', 'h3-int8', 'h3-minmax']:
        sources.append(ROOT / 'validation' / folder / 'complete.json')
    for sample in json.loads(CASES.read_text())['samples']:
        sources.extend([Path(sample['image']), Path(sample['tensor'])])
    lock = {str(path.resolve()): digest(path) for path in sources}
    lock.update(identity['source_sha256'])
    lock.update(c2['sources'])
    write_json(OUT / 'input-lock.json', lock)
    print('Prepared D1/D2: same 128 targets, original Entropy cache, isolated public C++ Builder', flush=True)


def run(mode):
    lock = json.loads((OUT / 'input-lock.json').read_text())
    verify(lock)
    folder = OUT / mode
    if (folder / 'complete.json').exists():
        raise ValueError('Preserve completed experiment')
    if mode == 'd2' and not (OUT / 'd1/complete.json').exists():
        raise ValueError('Complete D1 first')
    with (folder / 'build.log').open('w') as log:
        subprocess.run([str(BUILDER), str(folder / 'config.json'), str(folder)], stdout=log, stderr=subprocess.STDOUT, check=True)
    meta = json.loads((folder / 'build-meta.json').read_text())
    if meta['cache_reads'] < 1 or meta['batch_requests'] != 0 or meta['applied_range_count'] != 128:
        raise ValueError('Cache or mapping contract failed')
    for path in ['tensor', 'image']:
        with (folder / (path + '.log')).open('w') as log:
            subprocess.run([str(RUNNER), 'run', str(folder / 'model.engine'), str(CASES), path, str(folder / path)], stdout=log, stderr=subprocess.STDOUT, check=True)
    verify(lock)
    write_json(folder / 'complete.json', {'engine_sha256': digest(folder / 'model.engine'), 'input_lock_sha256': digest(OUT / 'input-lock.json'),
               'development_images': 46, 'applied_range_count': 128, 'original_cache_sha256': meta['original_cache_sha256'],
               'files': {str(path.relative_to(folder)): digest(path) for path in folder.rglob('*') if path.is_file()}})
    print(mode + ': build and both development paths complete', flush=True)


if __name__ == '__main__':
    if len(sys.argv) != 2 or sys.argv[1] not in ['prepare', 'd1', 'd2']:
        raise SystemExit('Usage: run_range_intervention.py prepare|d1|d2')
    prepare() if sys.argv[1] == 'prepare' else run(sys.argv[1])
