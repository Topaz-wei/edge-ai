# H4.1-B 复用已核验的计时清单，单独执行逐层分析，保留无分析器计时和原始层信息。
import subprocess
from pathlib import Path

from detector_reference import digest, write_json
from h4_engines import OUT
from run_range_intervention import verify
from run_selective_fp16 import read

DEST = OUT / 'profile'


def main():
    source = OUT / 'timing/manifest.json'
    manifest = read(source)
    if digest(source) != read(source.parent / 'complete.json')['manifest.json']:
        raise ValueError('Timing manifest mismatch')
    verify(manifest['sources'])
    for run in manifest['runs']:
        prefix = str(DEST / run['label'])
        args = run['args']
        if args[0] != '/usr/src/tensorrt/bin/trtexec' or not args[-1].startswith('--exportTimes='):
            raise ValueError('Unexpected timing command')
        run['args'] = args[:-1] + [
            '--exportTimes=' + prefix + '.times.json',
            '--separateProfileRun', '--dumpProfile',
            '--exportProfile=' + prefix + '.profile.json',
            '--exportLayerInfo=' + prefix + '.layers.json'
        ]
    manifest['sources'][str(source)] = digest(source)
    manifest['sources'][str(Path(__file__).resolve())] = digest(Path(__file__))
    DEST.mkdir()
    write_json(
        DEST / 'manifest.json',
        manifest
    )
    for run in manifest['runs']:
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
    verify(manifest['sources'])
    write_json(
        DEST / 'complete.json',
        {p.name: digest(p) for p in DEST.iterdir()}
    )


if __name__ == '__main__':
    main()
