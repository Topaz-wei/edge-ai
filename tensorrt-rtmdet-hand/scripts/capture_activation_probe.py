# 分阶段执行ORT与C++诊断构建/推理；仅有哈希验证通过的完成阶段可以跳过。
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
import onnxruntime as ort
from detector_reference import ROOT, digest, write_json
from prepare_activation_probe import OUT

BINARY = ROOT.parent / 'build-shared/tensorrt-rtmdet-hand/rtmdet_probe'


def check_inputs():
    lock = json.loads((OUT / 'input-lock.json').read_text())
    for path, expected in lock.items():
        if digest(Path(path)) != expected:
            raise ValueError('Input changed: ' + path)
    return digest(OUT / 'input-lock.json')


def complete(path, files):
    check_inputs()
    write_json(path, {'input_lock_sha256': digest(OUT / 'input-lock.json'),
                     'files': {str(p): digest(p) for p in files}})


def resumed(marker):
    if not marker.exists():
        return False
    record = json.loads(marker.read_text())
    if record['input_lock_sha256'] != check_inputs():
        raise ValueError('Input lock changed')
    for path, expected in record['files'].items():
        if digest(Path(path)) != expected:
            raise ValueError('Completed stage changed: ' + path)
    return True


def raw_checked(folder, sample, output):
    path = folder / (sample['id'] + '_' + output['file'] + '.bin')
    value = np.fromfile(path, dtype=np.float32)
    if value.size != np.prod(output['shape']) or not np.isfinite(value).all():
        raise ValueError('Invalid activation: ' + str(path))
    return value.reshape(output['shape'])


def capture_ort():
    marker = OUT / 'ort-complete.json'
    if resumed(marker):
        return
    config = json.loads((OUT / 'full.json').read_text())
    folder = OUT / 'ort'
    folder.mkdir(exist_ok=False)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(config['onnx'], sess_options=options, providers=['CPUExecutionProvider'])
    pilot = {s['id'] for s in json.loads((OUT / 'pilot.json').read_text())['samples']}
    samples = sorted(config['samples'], key=lambda s: s['id'] not in pilot)
    final_deltas = []
    for sample in samples:
        value = np.fromfile(sample['tensor'], dtype=np.float32).reshape(1,3,320,320)
        results = session.run([o['name'] for o in config['outputs']], {'input': value})
        for output, actual in zip(config['outputs'], results):
            if actual.shape != tuple(output['shape']) or not np.isfinite(actual).all():
                raise ValueError('Invalid ORT probe output')
            actual.tofile(folder / (sample['id'] + '_' + output['file'] + '.bin'))
        original = np.load(ROOT / 'validation/h0' / (sample['id'] + '.npz'))
        final_deltas.append({'id': sample['id'], 'boxes_max_abs': float(np.max(np.abs(results[0]-original['boxes']))),
                             'scores_max_abs': float(np.max(np.abs(results[1]-original['scores'])))})
    write_json(OUT / 'ort-final-drift.json', final_deltas)
    complete(marker, list(folder.glob('*.bin')) + [OUT / 'ort-final-drift.json', Path(__file__).resolve()])
    print('ORT captured:', len(samples), 'final max drift', max(s['boxes_max_abs'] for s in final_deltas), flush=True)


def run_cpp(args, log):
    with log.open('x') as stream:
        subprocess.run([str(BINARY)] + args, stdout=stream, stderr=subprocess.STDOUT, check=True)


def capture_trt(mode):
    engine = OUT / (mode + '.engine')
    marker = OUT / (mode + '-build-complete.json')
    if not resumed(marker):
        print('Building', mode, flush=True)
        run_cpp(['build-' + mode, str(OUT/'full.json'), str(engine), str(OUT)], OUT/(mode+'-build.log'))
        files = [BINARY, engine, Path(str(engine)+'.layers.json'), OUT/(mode+'-build.log'), Path(__file__).resolve()]
        if mode == 'int8':
            cache = Path(str(engine)+'.cache')
            # C++ verifyAndSave仅在285个样本全部消费且cache非空时成功。
            if 'Fresh calibration consumed 285 tensors' not in (OUT/(mode+'-build.log')).read_text():
                raise ValueError('Calibration consumption not verified')
            write_json(OUT/'int8-cache.meta.json', {'algorithm': 'IInt8EntropyCalibrator2', 'consumed': 285,
                'cache_reused': False, 'fp16_fallback': True, 'tf32': False, 'workspace_mib': 2048,
                'cache_sha256': digest(cache), 'onnx_sha256': digest(OUT/'probe.onnx'),
                'audit_sha256': digest(OUT/'audit.json'), 'engine_sha256': digest(engine)})
            files += [cache, OUT/'int8-cache.meta.json']
        complete(marker, files)
    for stage in ['pilot', 'full']:
        marker = OUT / (mode+'-'+stage+'-complete.json')
        if resumed(marker):
            continue
        config_path = OUT/(stage+'.json')
        folder = OUT/(mode+'-'+stage)
        print('Capturing', mode, stage, flush=True)
        run_cpp(['run', str(config_path), str(engine), str(folder)], OUT/(mode+'-'+stage+'.log'))
        config = json.loads(config_path.read_text())
        for sample in config['samples']:
            for output in config['outputs']:
                raw_checked(folder, sample, output)
        if int((folder/'complete.txt').read_text()) != len(config['samples']):
            raise ValueError('Incomplete C++ inference')
        complete(marker, list(folder.glob('*'))+[BINARY, engine, config_path])


if __name__ == '__main__':
    check_inputs()
    action = sys.argv[1]
    if action == 'ort':
        capture_ort()
    elif action in ['fp32', 'fp16', 'int8']:
        capture_trt(action)
    elif action == 'trt':
        for mode in ['fp32', 'fp16', 'int8']:
            capture_trt(mode)
    else:
        raise ValueError('Expected ort|fp32|fp16|int8|trt')
