# 复用已核验的回退配置与构建程序，组合保护 Backbone 和一个下游模块。
import sys
from pathlib import Path

import run_selective_fp16 as single
from detector_reference import digest, write_json
from run_range_intervention import verify

BASE = single.ROOT / 'experiments/h3_selective_fp16'
OUT = single.ROOT / 'experiments/h3_combined_fp16'
PAIRS = {'e1': 'neck', 'e2': 'head'}


def prepare():
    lock = single.read(BASE / 'input-lock.json')
    verify(lock)
    plan = single.read(BASE / 'module-plan.json')
    base = single.read(BASE / 'backbone/config.json')
    OUT.mkdir(exist_ok=False)
    sources = [Path(__file__), BASE / 'input-lock.json']
    for mode, partner in PAIRS.items():
        other = single.read(BASE / partner / 'config.json')
        if base['ranges'] != other['ranges']:
            raise ValueError('Range mismatch')
        constraints = base['constraints'] + other['constraints']
        names = [row['name'] for row in constraints]
        if len(set(names)) != len(names):
            raise ValueError('Overlapping constraints')
        folder = OUT / mode
        folder.mkdir()
        path = folder / 'config.json'
        write_json(
            path,
            {**base, 'mode': mode, 'constraints': constraints,
             'input_boundary_policy': 'Backbone protected, inspect both sides of ' + partner}
        )
        sources.append(path)
        print(mode, len(names), sum(row['op'] == 'Conv' for row in constraints))
    lock.update({str(path.resolve()): digest(path) for path in sources})
    write_json(
        OUT / 'input-lock.json',
        lock
    )


if __name__ == '__main__':
    action = sys.argv[1]
    if action == 'prepare':
        prepare()
    elif action in [*PAIRS, 'all']:
        single.OUT = OUT
        for mode in PAIRS:
            if action in ['all', mode]:
                single.run(mode)
    else:
        raise SystemExit('Expected prepare|all|e1|e2')
