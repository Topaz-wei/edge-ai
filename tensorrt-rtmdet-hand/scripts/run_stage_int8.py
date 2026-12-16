# 用同一套浮点约束作对照，仅释放 Stage3、Stage4 或两者的层精度约束。
import sys
from pathlib import Path

import onnx

import run_selective_fp16 as single
from detector_reference import digest, write_json
from run_range_intervention import verify

BASE = single.OUT
OUT = single.ROOT / 'experiments/h3_stage_int8'
MODES = {'g1': ['stage3'], 'g2': ['stage4'], 'g3': ['stage3', 'stage4'], 'g0': []}


def prepare():
    lock = single.read(BASE / 'input-lock.json')
    verify(lock)
    base = single.read(BASE / 'd2_repeat/config.json')
    plan = single.read(BASE / 'module-plan.json')
    rows = [row for key in ['backbone', 'neck', 'head'] for row in plan[key]['constraints']]
    model = onnx.load(base['onnx'])
    producers = {name: node for node in model.graph.node for name in node.output}

    def upstream(output):
        pending = [output]
        names = set()
        while pending:
            node = producers.get(pending.pop())
            if node is not None and node.name not in names:
                names.add(node.name)
                pending.extend(node.input)
        return names

    groups = {'stage3': upstream('870') - upstream('811'),
              'stage4': upstream('923') - upstream('870')}
    if not set.union(*groups.values()) <= {row['name'] for row in rows}:
        raise ValueError('Incomplete stage coverage')
    OUT.mkdir()
    sources = [Path(__file__), BASE / 'input-lock.json']
    for mode, targets in MODES.items():
        folder = OUT / mode
        folder.mkdir()
        path = folder / 'config.json'
        allowed = {name for key in targets for name in groups[key]}
        constraints = [row for row in rows if row['name'] not in allowed]
        conv = [row['name'] for row in rows if row['name'] in allowed and row['op'] == 'Conv']
        write_json(
            path,
            {**base, 'mode': mode, 'constraints': constraints, 'allowed_convs': conv,
             'targets': targets, 'input_boundary_policy': 'Protect upstream, allow conversion at stage entry'}
        )
        sources.append(path)
        print(
            mode,
            conv
        )
    lock.update({str(path.resolve()): digest(path) for path in sources})
    write_json(
        OUT / 'input-lock.json',
        lock
    )


if __name__ == '__main__':
    action = sys.argv[1]
    if action == 'prepare':
        prepare()
    elif action in [*MODES, 'all']:
        single.OUT = OUT
        for mode in MODES:
            if action in ['all', mode]:
                single.run(mode)
    else:
        raise SystemExit('Expected prepare|all|g0|g1|g2|g3')
