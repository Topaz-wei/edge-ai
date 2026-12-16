"""H4.1-C 以冻结的 Backbone 配置生成四组独立计算与输出约束。"""
import sys
from pathlib import Path

import onnx
import run_selective_fp16 as single
from detector_reference import ROOT, digest, write_json
from run_selective_fp16 import read, verify, verify_hashes

BASE = single.OUT
OUT = ROOT / 'experiments/h4_constraints'
BUILDER = ROOT.parent / 'build-constraints/rtmdet_constraints'
MODES = ['p1', 'p2', 'p3', 'p4']


def prepare():
    lock = read(BASE / 'input-lock.json')
    verify(lock)
    base = BASE / 'backbone'
    verify_hashes(
        base,
        read(base / 'complete.json')['files']
    )
    config = read(base / 'config.json')
    model = onnx.load(config['onnx'])
    exits = {node.name for node in model.graph.node if set(node.output) & {'811', '870', '923'}}
    sources = [BUILDER, Path(__file__).resolve(), ROOT / 'apps/h4_constraints.patch',
               ROOT / 'scripts/build_constraints.sh', ROOT / 'datasets/driver-reviewed.json',
               base / 'complete.json', base / 'model.engine', ROOT / 'engines/rtmdet_hand_fp16.engine']
    OUT.mkdir()
    for mode in MODES:
        rows = []
        for layer in config['constraints']:
            compute = mode in ('p1', 'p2') or layer['op'] == 'Conv'
            output = mode in ('p1', 'p4') and layer['name'] in exits
            if compute or output:
                rows.append(dict(
                    layer,
                    compute=int(compute),
                    output=int(output)
                ))
        counts = (sum(row['compute'] for row in rows), sum(row['output'] for row in rows))
        if counts != (176 if mode in ('p1', 'p2') else 53, 3 if mode in ('p1', 'p4') else 0):
            raise ValueError(counts)
        path = OUT / mode / 'config.json'
        write_json(
            path,
            dict(
                config,
                mode=mode,
                constraints=rows
            )
        )
        sources.append(path)
    lock.update({str(path): digest(path) for path in sources})
    write_json(
        OUT / 'input-lock.json',
        lock
    )


if __name__ == '__main__':
    single.OUT = OUT
    single.BUILDER = BUILDER
    if sys.argv[1:] == ['prepare']:
        prepare()
    elif sys.argv[1:] == ['all']:
        for mode in MODES:
            single.run(mode)
    elif len(sys.argv) == 2 and sys.argv[1] in MODES:
        single.run(sys.argv[1])
    else:
        raise SystemExit('prepare|all|p1|p2|p3|p4')
