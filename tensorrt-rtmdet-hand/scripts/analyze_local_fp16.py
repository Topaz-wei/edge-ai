# 沿实际 Reformat 路径检查局部回退边界，复用组合实验的检测和来源审计。
from pathlib import Path

from analyze_combined_fp16 import evaluate
from detector_reference import ROOT, digest, write_json
from run_local_fp16 import BLOCKS, MODES, OUT
from run_range_intervention import verify
from run_selective_fp16 import read


def trace(
    layers,
    target
):
    # 710 和 752 均只有一个 ONNX 消费者，拒绝歧义路径。
    current = target
    path = []
    seen = set()
    while current not in seen:
        seen.add(current)
        consumers = [(layer, value) for layer in layers for value in layer['Inputs']
                     if value['Name'] == current]
        if len(consumers) != 1:
            raise ValueError('Ambiguous boundary ' + current)
        layer, value = consumers[0]
        path.append({'consumer': layer['Name'], 'input': value})
        if layer['LayerType'] != 'Reformat':
            if BLOCKS[target][3] not in layer['Name'] or 'Weights' not in layer:
                raise ValueError('Unexpected downstream convolution')
            return path
        if len(layer['Outputs']) != 1 or layer['Outputs'][0]['Dimensions'] != value['Dimensions']:
            raise ValueError('Unexpected layout change')
        current = layer['Outputs'][0]['Name']
    raise ValueError('Cyclic reformat path')


def analyze(mode):
    folder = OUT / mode
    result = evaluate(folder)
    layers = read(folder / 'layers.json')['Layers']
    paths = {}
    for name in MODES[mode]:
        path = trace(
            layers,
            name
        )
        if not all('FP16' in step['input']['Format/Datatype'].upper() for step in path):
            raise ValueError('Non-FP16 boundary ' + name)
        paths[name] = path
    result['protected_paths'] = paths
    return result


if __name__ == '__main__':
    verify(read(OUT / 'input-lock.json'))
    results = {mode: analyze(mode) for mode in MODES}
    scripts = [Path(__file__), ROOT / 'scripts/analyze_combined_fp16.py']
    write_json(
        ROOT / 'benchmarks/h3-local-fp16.json',
        {'results': results, 'input_lock_sha256': digest(OUT / 'input-lock.json'),
         'analysis': {path.name: digest(path) for path in scripts},
         'development_images': 46, 'validation_used': False}
    )
