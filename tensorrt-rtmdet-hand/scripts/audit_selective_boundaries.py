# 本文件补充核验模块交界的可见格式和受保护卷积 I/O；只读已完成的实验产物。
import json
import re
import sys
from pathlib import Path

import onnx

from detector_reference import ROOT, digest, write_json
from run_selective_fp16 import OUT, MODES, read
from run_range_intervention import verify
from validate_int8 import verify_hashes
from analyze_range_intervention import inspector_summary


def audit_mode(
    mode,
    shapes,
    model
):
    folder = OUT / mode
    completion = read(folder / 'complete.json')
    verify_hashes(
        folder,
        completion['files']
    )
    if completion['input_lock_sha256'] != digest(OUT / 'input-lock.json'):
        raise ValueError('Invalid completion identity')
    plan = read(OUT / 'module-plan.json')[mode]
    layers = read(folder / 'layers.json')['Layers']
    external_inputs = {value.name for value in model.graph.input}
    selected = set(plan['nodes'])
    inputs = set(plan['input_boundaries'])
    for node in model.graph.node:
        if node.name in selected:
            inputs.update(set(node.input) & external_inputs)
    boundary_names = sorted(inputs | set(plan['output_boundaries']))
    targets = [{'tensor': name, 'shape': shapes[name]} for name in boundary_names]
    boundaries = inspector_summary(
        folder / 'layers.json',
        targets,
        shapes
    )['target_boundaries']
    convolutions = []
    for constraint in plan['constraints']:
        if constraint['op'] != 'Conv':
            continue
        pattern = re.compile(r'(?<![A-Za-z0-9_])' + re.escape(constraint['name']) + r'(?![A-Za-z0-9_])')
        found = [layer for layer in layers if pattern.search(layer['Name']) and 'Weights' in layer]
        if not found:
            raise ValueError('Unmapped protected convolution: ' + constraint['name'])
        for layer in found:
            if layer['Weights']['Type'] not in ['Half', 'Float']:
                raise ValueError('Protected convolution still has INT8 weights')
            formats = [tensor.get('Format/Datatype', '') for tensor in layer.get('Inputs', []) + layer.get('Outputs', [])]
            if any('INT8' in value.upper() for value in formats):
                raise ValueError('Protected convolution has visible INT8 I/O: ' + constraint['name'])
        convolutions.append({'onnx_node': constraint['name'], 'execution_layers': found})
    return {
        'input_boundaries': sorted(inputs),
        'output_boundaries': plan['output_boundaries'],
        'boundary_evidence': boundaries,
        'protected_convolutions': len(convolutions),
        'all_protected_convolutions_have_float_weights_and_io': True,
        'convolution_evidence': convolutions,
        'meaning': 'A boundary can have both floating and INT8 representations; upstream loss is not undone by dequantization.'
    }


def main():
    verify(read(OUT / 'input-lock.json'))
    model = onnx.shape_inference.infer_shapes(onnx.load(str(ROOT / 'models/rtmdet_hand_pre_nms.onnx')))
    values = list(model.graph.input) + list(model.graph.value_info) + list(model.graph.output)
    shapes = {value.name: [dimension.dim_value for dimension in value.type.tensor_type.shape.dim] for value in values}
    modes = MODES if len(sys.argv) == 1 else [sys.argv[1]]
    if any(mode not in MODES for mode in modes):
        raise ValueError('Unknown mode')
    result = {mode: audit_mode(mode, shapes, model) for mode in modes}
    destination = OUT / ('boundary-audit.json' if len(sys.argv) == 1 else modes[0] + '-boundary-audit.json')
    write_json(
        destination,
        {'input_lock_sha256': digest(OUT / 'input-lock.json'),
         'script_sha256': digest(Path(__file__).resolve()), 'results': result}
    )
    print(json.dumps({mode: {'protected_convolutions': row['protected_convolutions'],
                            'boundaries': {item['tensor']: item['status'] for item in row['boundary_evidence']}}
                      for mode, row in result.items()}, indent=2))


if __name__ == '__main__':
    main()
