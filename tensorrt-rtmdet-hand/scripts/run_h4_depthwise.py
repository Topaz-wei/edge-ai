"""H4.1-D 基于 P3 只解除 Backbone 深度卷积计算约束，复用 H4.1-C 构建入口。"""
from pathlib import Path
import sys

import onnx

import run_selective_fp16 as single
from detector_reference import ROOT, digest, write_json
from run_constraints import BUILDER, OUT as PREVIOUS
from run_selective_fp16 import read, verify, verify_hashes

OUT = ROOT / 'experiments/h4_depthwise'
P3 = PREVIOUS / 'p3'
P5 = OUT / 'p5'


def prepare():
    lock = read(PREVIOUS / 'input-lock.json')
    verify(lock)
    complete = read(P3 / 'complete.json')
    verify_hashes(
        P3,
        complete['files']
    )
    if complete['input_lock_sha256'] != digest(PREVIOUS / 'input-lock.json'):
        raise ValueError('P3 lock mismatch')
    config = read(P3 / 'config.json')
    graph = onnx.shape_inference.infer_shapes(onnx.load(config['onnx'])).graph
    channels = {v.name: v.type.tensor_type.shape.dim[1].dim_value for v in graph.value_info
                if len(v.type.tensor_type.shape.dim) == 4}
    nodes = {node.name: node for node in graph.node}
    released = []
    kept = []
    for row in config['constraints']:
        node = nodes[row['name']]
        if node.op_type != 'Conv' or row['compute'] != 1 or row['output'] or row['precision'] != 'fp16':
            raise ValueError(row)
        groups = next(
            (a.i for a in node.attribute if a.name == 'group'),
            1
        )
        if groups == 1:
            kept.append(row)
        elif groups == channels[node.input[0]]:
            released.append(node.name)
        else:
            raise ValueError(node.name)
    if len(set(released)) != 16 or len(kept) != 37:
        raise ValueError('Unexpected backbone partition')
    OUT.mkdir()
    write_json(
        P5 / 'config.json',
        dict(
            config,
            mode='p5',
            constraints=kept
        )
    )
    write_json(
        OUT / 'released.json',
        released
    )
    for path in [Path(__file__).resolve(), P3 / 'complete.json', P3 / 'model.engine',
                 PREVIOUS / 'input-lock.json', P5 / 'config.json', OUT / 'released.json']:
        lock[str(path)] = digest(path)
    write_json(
        OUT / 'input-lock.json',
        lock
    )
    print(released)


if __name__ == '__main__':
    if sys.argv[1:] == ['prepare']:
        prepare()
    elif sys.argv[1:] == ['build']:
        single.OUT = OUT
        single.BUILDER = BUILDER
        single.run('p5')
    else:
        raise SystemExit('prepare|build')
