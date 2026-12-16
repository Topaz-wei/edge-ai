# F1～F3 保护出口两侧的 Conv 和 SiLU，沿用 D2 范围及双路径执行入口。
import sys
from pathlib import Path

import run_selective_fp16 as single
from detector_reference import digest, write_json
from run_range_intervention import verify

BASE = single.OUT
OUT = single.ROOT / 'experiments/h3_local_fp16'
BLOCKS = {
    '710': 'Conv_6 Sigmoid_7 Mul_8 Conv_9 Sigmoid_10 Mul_11'.split(),
    '752': 'Conv_39 Sigmoid_40 Mul_41 Conv_42 Sigmoid_43 Mul_44'.split()
}
MODES = {'f1': ['710'], 'f2': ['752'], 'f3': list(BLOCKS)}


def prepare():
    lock = single.read(BASE / 'input-lock.json')
    verify(lock)
    base = single.read(BASE / 'd2_repeat/config.json')
    backbone = single.read(BASE / 'backbone/config.json')
    layers = {row['name']: row for row in backbone['constraints']}
    OUT.mkdir()
    sources = [Path(__file__), BASE / 'input-lock.json']
    for mode, targets in MODES.items():
        folder = OUT / mode
        folder.mkdir()
        config = folder / 'config.json'
        constraints = [layers[name] for target in targets for name in BLOCKS[target]]
        write_json(
            config,
            {**base, 'mode': mode, 'constraints': constraints, 'targets': targets}
        )
        sources.append(config)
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
        raise SystemExit('Expected prepare|all|f1|f2|f3')
