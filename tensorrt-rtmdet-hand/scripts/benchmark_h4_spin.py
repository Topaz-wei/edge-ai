# 原有 Engine 串行交错计时，保留 trtexec 全部样本及运行日志。
import random
import subprocess
from pathlib import Path

from detector_reference import digest, write_json
from h4_engines import FOLDERS, OUT, engine
from run_range_intervention import verify
from run_selective_fp16 import CASES, read

import sys
SPIN = True
DEST = OUT / ('spin' if SPIN else 'timing')
TRT = Path('/usr/src/tensorrt/bin/trtexec')


def main():
    engines = {name: engine(name) for name in FOLDERS}
    samples = read(CASES)['samples']
    DEST.mkdir(parents=True)
    sources = [*engines.values(), TRT, Path(__file__), Path(__file__).with_name('h4_engines.py')]
    runs = []
    for seed, index in enumerate([0, 17, 44]):
        tensor = Path(samples[index]['tensor'])
        sources.append(tensor)
        order = list(engines)
        random.Random(seed).shuffle(order)
        for name in order:
            label = str(seed) + '_' + name
            args = [str(TRT), '--loadEngine=' + str(engines[name]), '--loadInputs=input:' + str(tensor),
                    '--streams=1', '--warmUp=1000', '--duration=3', '--iterations=500',
                    '--exportTimes=' + str(DEST / (label + '.json'))]
            if SPIN:
                args.append('--useSpinWait')
            runs.append({'label': label, 'mode': name, 'sample': samples[index]['id'], 'args': args})
    lock = {str(path.resolve()): digest(path) for path in sources}
    write_json(
        DEST / 'manifest.json',
        {'sources': lock, 'runs': runs}
    )
    for run in runs:
        with (DEST / (run['label'] + '.log')).open('x') as log:
            subprocess.run(
                run['args'],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True
            )
        print(
            run['label'],
            flush=True
        )
    verify(lock)
    write_json(
        DEST / 'complete.json',
        {p.name: digest(p) for p in DEST.iterdir()}
    )


if __name__ == '__main__':
    main()
