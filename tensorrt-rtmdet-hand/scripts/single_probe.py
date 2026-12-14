# H3.1-C独立单点模型与Pilot采集；始终保留最终输出并隔离每点的engine/cache。
import copy
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
from detector_reference import ROOT, digest, write_json
from analyze_int8_branches import verify_sources
from capture_activation_probe import raw_checked

OUT = ROOT / 'validation/h3-single-probes'
BINARY = ROOT.parent / 'build-shared/tensorrt-rtmdet-hand/rtmdet_probe'
POINTS = {'1521': [1,8,160,160], '702': [1,8,160,160], '752': [1,32,80,80]}


def expose_one(model, name):
    if [o.name for o in model.graph.output] != ['1442', '1415']:
        raise ValueError('Expected exactly the two original final outputs')
    if name in ['1442', '1415']:
        raise ValueError('Probe duplicates a final output')
    result = onnx.shape_inference.infer_shapes(copy.deepcopy(model))
    values = {v.name: v for v in list(result.graph.value_info)+list(result.graph.input)}
    if name not in values or values[name].type.tensor_type.elem_type != onnx.TensorProto.FLOAT:
        raise ValueError('Missing or non-FP32 probe')
    result.graph.output.append(copy.deepcopy(values[name]))
    onnx.checker.check_model(result)
    return result


def check_lock():
    lock = json.loads((OUT/'input-lock.json').read_text())
    for path, expected in lock.items():
        if digest(Path(path)) != expected:
            raise ValueError('Changed input: '+path)
    return digest(OUT/'input-lock.json')


def done(marker, files):
    write_json(marker, {'input_lock_sha256': check_lock(),
                        'files': {str(p): digest(p) for p in files}})


def resume(marker):
    if not marker.exists():
        return False
    value = json.loads(marker.read_text())
    if value['input_lock_sha256'] != check_lock():
        raise ValueError('Input lock changed')
    for path, expected in value['files'].items():
        if digest(Path(path)) != expected:
            raise ValueError('Completed artifact changed: '+path)
    return True


def prepare():
    verify_sources()
    if OUT.exists():
        raise ValueError('Single probe directory already exists')
    source = ROOT/'models/rtmdet_hand_pre_nms.onnx'
    model = onnx.load(str(source))
    cases = json.loads((ROOT/'validation/h3-activation/pilot.json').read_text())['samples']
    if len(cases) != 8:
        raise ValueError('Expected eight fixed development pilot samples')
    OUT.mkdir()
    files = [source, BINARY, ROOT/'configs/rtmdet_hand_reference.json',
             ROOT/'validation/h3-activation/pilot.json', ROOT/'validation/h3-int8/audit.json',
             Path(__file__).resolve(), ROOT/'apps/activation_probe.cpp',
             ROOT/'scripts/activation_metrics.py', ROOT/'scripts/capture_activation_probe.py']
    files += [Path(s['tensor']) for s in cases]
    files += list((ROOT/'engines').glob('*.engine'))
    files += list((ROOT/'engines').glob('*.layers.json'))
    files += list((ROOT/'validation/h3-int8').glob('*.cache'))
    for name, shape in POINTS.items():
        folder = OUT/name
        folder.mkdir()
        probe = expose_one(model, name)
        actual = [d.dim_value for d in probe.graph.output[-1].type.tensor_type.shape.dim]
        if actual != shape:
            raise ValueError('Probe shape mismatch')
        onnx.save(probe, str(folder/'probe.onnx'))
        audit = json.loads((ROOT/'validation/h3-int8/audit.json').read_text())
        audit['onnx_path'] = str(folder/'probe.onnx')
        audit['onnx_sha256'] = digest(folder/'probe.onnx')
        write_json(folder/'audit.json', audit)
        config = {'onnx': str(folder/'probe.onnx'), 'audit': str(folder/'audit.json'),
                  'samples': cases, 'outputs': [
                      {'name':'1442','file':'boxes','shape':[1,2100,4]},
                      {'name':'1415','file':'scores','shape':[1,2100,1]},
                      {'name':name,'file':'activation','shape':shape}]}
        write_json(folder/'pilot.json', config)
        files += [folder/'probe.onnx', folder/'audit.json', folder/'pilot.json']
        files += [Path(s['path']) for s in audit['samples']]
    write_json(OUT/'input-lock.json', {str(p): digest(p) for p in files})
    print('Prepared three independent ONNX graphs, each with exactly three outputs', flush=True)


def capture_ort(name):
    folder = OUT/name
    marker = folder/'ort-complete.json'
    if resume(marker):
        return
    check_lock()
    config = json.loads((folder/'pilot.json').read_text())
    raw = folder/'ort'
    raw.mkdir(exist_ok=False)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(config['onnx'], sess_options=options, providers=['CPUExecutionProvider'])
    for sample in config['samples']:
        value = np.fromfile(sample['tensor'], dtype=np.float32).reshape(1,3,320,320)
        outputs = session.run([o['name'] for o in config['outputs']], {'input':value})
        gold = np.load(ROOT/'validation/h0'/(sample['id']+'.npz'))
        if not np.array_equal(outputs[0],gold['boxes']) or not np.array_equal(outputs[1],gold['scores']):
            raise ValueError('ORT final output changed: inspect before continuing')
        for spec, output in zip(config['outputs'],outputs):
            if output.dtype != np.float32 or list(output.shape) != spec['shape'] or not np.isfinite(output).all():
                raise ValueError('Invalid ORT activation')
            output.tofile(raw/(sample['id']+'_'+spec['file']+'.bin'))
    done(marker, list(raw.glob('*')))
    print(name, 'ORT pilot complete, final drift zero', flush=True)


def cpp(args, log):
    with log.open('x') as stream:
        subprocess.run([str(BINARY)]+args, stdout=stream, stderr=subprocess.STDOUT, check=True)


def capture_trt(name, mode):
    folder = OUT/name
    config_path = folder/'pilot.json'
    config = json.loads(config_path.read_text())
    engine = folder/(mode+'.engine')
    marker = folder/(mode+'-build-complete.json')
    if not resume(marker):
        check_lock()
        log = folder/(mode+'-build.log')
        print('Building', name, mode, flush=True)
        cpp(['build-'+mode,str(config_path),str(engine),str(folder)], log)
        files = [engine,Path(str(engine)+'.layers.json'),log,BINARY]
        if mode == 'int8':
            if 'Fresh calibration consumed 285 tensors' not in log.read_text():
                raise ValueError('Incomplete fresh calibration')
            cache = Path(str(engine)+'.cache')
            meta = folder/'cache.meta.json'
            write_json(meta, {'consumed':285,'reused':False,'algorithm':'IInt8EntropyCalibrator2',
                'workspace_mib':2048,'tf32':False,'fp16_fallback':True,
                'cache_sha256':digest(cache),'engine_sha256':digest(engine),
                'onnx_sha256':digest(folder/'probe.onnx'),'audit_sha256':digest(folder/'audit.json')})
            files += [cache,meta]
        done(marker,files)
    marker = folder/(mode+'-pilot-complete.json')
    if resume(marker):
        return
    raw = folder/(mode+'-pilot')
    cpp(['run',str(config_path),str(engine),str(raw)],folder/(mode+'-pilot.log'))
    for sample in config['samples']:
        for spec in config['outputs']:
            raw_checked(raw,sample,spec)
    if int((raw/'complete.txt').read_text()) != 8:
        raise ValueError('Incomplete pilot')
    done(marker,list(raw.glob('*'))+[engine,BINARY])
    print('Completed pilot:',name,mode,flush=True)


if __name__ == '__main__':
    action = sys.argv[1]
    if action == 'prepare':
        prepare()
    elif action == 'ort':
        for name in POINTS:
            capture_ort(name)
    elif action == 'all':
        for name in POINTS:
            for mode in ['fp32','fp16','int8']:
                capture_trt(name,mode)
    elif action in POINTS and sys.argv[2] in ['fp32','fp16','int8']:
        capture_trt(action,sys.argv[2])
    else:
        raise ValueError('Usage: single_probe.py prepare|ort|all|<1521|702|752> <fp32|fp16|int8>')
