"""H4.1-C 交错重测六个引擎，吞吐计时和逐层采样分别执行。"""
import subprocess
from pathlib import Path

from detector_reference import ROOT, digest, write_json
from h4_engines import engine
from run_constraints import OUT, MODES
from run_selective_fp16 import CASES, read, verify, verify_hashes

DEST = OUT / 'profile'


def manifest():
    sources = read(OUT / 'input-lock.json')
    verify(sources)
    engines = {'fp16': engine('fp16'), 'p0': engine('backbone')}
    for mode in MODES:
        folder = OUT / mode
        marker = folder / 'complete.json'
        complete = read(marker)
        verify_hashes(
            folder,
            complete['files']
        )
        if complete['input_lock_sha256'] != digest(OUT / 'input-lock.json'):
            raise ValueError(mode)
        engines[mode] = folder / 'model.engine'
        sources[str(marker)] = digest(marker)
        sources[str(engines[mode])] = complete['files']['model.engine']
    exe = '/usr/src/tensorrt/bin/trtexec'
    sources[exe] = digest(Path(exe))
    sources[str(Path(__file__).resolve())] = digest(Path(__file__))
    samples = read(CASES)['samples']
    runs = []
    for i, index in enumerate([0, 17, 44]):
        sample = samples[index]
        # 各引擎分别处在前、中、后段一次。
        order = list(engines)
        for mode in order[2*i:] + order[:2*i]:
            label = f'{i}_{mode}'
            prefix = str(DEST / label)
            args = [exe, '--loadEngine=' + str(engines[mode]), '--loadInputs=input:' + sample['tensor'],
                    '--streams=1', '--warmUp=1000', '--duration=3', '--iterations=500',
                    '--exportTimes=' + prefix + '.times.json', '--separateProfileRun', '--dumpProfile',
                    '--exportProfile=' + prefix + '.profile.json', '--exportLayerInfo=' + prefix + '.layers.json']
            runs.append(dict(
                label=label,
                mode=mode,
                sample=sample['id'],
                args=args
            ))
    return {'sources': sources, 'runs': runs}


if __name__ == '__main__':
    plan = manifest()
    DEST.mkdir()
    write_json(
        DEST / 'manifest.json',
        plan
    )
    for run in plan['runs']:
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
    verify(plan['sources'])
    write_json(
        DEST / 'complete.json',
        {p.name: digest(p) for p in DEST.iterdir()}
    )
