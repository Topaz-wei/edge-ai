# MinMax 对照执行编排：先审计285个输入，再由C++构建校准，最后复用既有C++入口跑开发集。
import json
import subprocess
import sys
from pathlib import Path
from audit_int8 import audit
from detector_reference import ROOT, digest, write_json

OUT = ROOT / 'validation/h3-minmax'
ENGINE = ROOT / 'engines/rtmdet_hand_int8_minmax_fp16.engine'
CACHE = OUT / 'rtmdet_hand_int8.cache'
BUILDER = ROOT.parent / 'build-shared/tensorrt-rtmdet-hand/rtmdet_minmax'
RUNNER = ROOT.parent / 'build-shared/tensorrt-rtmdet-hand/rtmdet_offline'
CONFIG = ROOT / 'configs/rtmdet_hand_int8_minmax.json'
CASES = ROOT / 'validation/h0/cases.json'


def prepare():
    identity = audit()
    OUT.mkdir(exist_ok=False)
    write_json(OUT / 'audit.json', identity)
    source_files = [BUILDER, RUNNER, CONFIG, CASES, OUT / 'audit.json', Path(__file__).resolve(),
                    ROOT / 'scripts/audit_int8.py', ROOT / 'src/calibrator.cpp', ROOT / 'include/calibrator.hpp',
                    ROOT / 'apps/build_minmax.cpp', ROOT / 'include/minmax_calibrator.hpp', ROOT.parent / 'trt-runtime/src/builder.cpp']
    for sample in json.loads(CASES.read_text())['samples']:
        source_files += [Path(sample['image']), Path(sample['tensor'])]
    source_hashes = {str(path): digest(path) for path in source_files}
    source_hashes.update(identity['source_sha256'])
    write_json(OUT / 'input-lock.json', source_hashes)
    subprocess.run(
        [str(BUILDER), 'audit', str(OUT / 'audit.json'), str(CONFIG), str(ENGINE), str(CACHE)],
        check=True
    )
    print('Prepared H3 audit and locked inputs', flush=True)


def build():
    if (OUT / 'complete.json').exists() or ENGINE.exists() or CACHE.exists():
        raise ValueError('H3 artifacts already exist; preserve the prior experiment')
    identity = json.loads((OUT / 'input-lock.json').read_text())
    assert all(digest(Path(path)) == sha for path, sha in identity.items())
    with (OUT / 'build.log').open('w') as log:
        subprocess.run(
            [str(BUILDER), 'build', str(OUT / 'audit.json'), str(CONFIG), str(ENGINE), str(CACHE)],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True
        )
    metadata = json.loads(Path(str(CACHE) + '.meta.json').read_text())
    assert metadata['consumed'] == 285 and metadata['cache_reused'] == 0
    assert metadata['cache_sha256'] == digest(CACHE) and metadata['engine_sha256'] == digest(ENGINE)
    assert metadata['audit_sha256'] == digest(OUT / 'audit.json')
    assert metadata['config_sha256'] == digest(CONFIG)
    print('INT8 calibration/build complete: 285 real inputs', flush=True)
    for mode in ['tensor', 'image']:
        with (OUT / (mode + '.log')).open('w') as log:
            subprocess.run(
                [str(RUNNER), 'run', str(ENGINE), str(CASES), mode, str(OUT / mode)],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True
            )
    assert all(digest(Path(path)) == sha for path, sha in identity.items())
    write_json(OUT / 'complete.json', {
        'engine_sha256': digest(ENGINE), 'cache_sha256': digest(CACHE),
        'inspector_sha256': digest(Path(str(ENGINE) + '.layers.json')),
        'input_lock_sha256': digest(OUT / 'input-lock.json'),
        'consumed': metadata['consumed'], 'development_images': 46,
        'outputs_sha256': {str(path.relative_to(OUT)): digest(path) for path in OUT.rglob('*') if path.is_file()}
    })
    print('H3 both development input paths complete', flush=True)


if __name__ == '__main__':
    if len(sys.argv) != 2 or sys.argv[1] not in ['prepare', 'build']:
        raise SystemExit('Usage: run_int8.py prepare|build')
    prepare() if sys.argv[1] == 'prepare' else build()
