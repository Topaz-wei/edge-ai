"""H4.3 按 H4.2 的驾驶员手框身份配对，用同一 RTMPose FP32 引擎处理原图。"""
from pathlib import Path
import subprocess
import sys

from detector_reference import ROOT, digest, write_json, postprocess
from evaluate_h4 import SOURCE, ranked_matches, validate
from h4_engines import FOLDERS, engine
from run_selective_fp16 import CASES, read, verify, verify_hashes
from validate_int8 import load_raw

POSE = ROOT.parent / 'tensorrt-rtmpose-hand'
RUNNER = ROOT.parent / 'build-shared/tensorrt-rtmpose-hand/rtmpose_fp32'
ENGINE = POSE / 'engines/rtmpose_hand_fp32.engine'
OUT = ROOT / 'experiments/h4_pose'
MANIFEST = OUT / 'cases.json'
MODES = ['fp16', 'backbone', 'e1']


def matched(frame, detections):
    # 逐个加入已按分数降序排列的检测，保留忽略区过滤前的框与匹配身份。
    count = 0
    for index, detection in enumerate(detections):
        events = ranked_matches(
            [frame],
            [detections[:index + 1]],
            .5
        )
        if len(events) == count:
            continue
        score, key = events[-1]
        if key is None or score != detection[4]:
            raise ValueError('Unexpected detection ' + frame['id'])
        count += 1
        yield key, detection


def prepare():
    samples = read(CASES)['samples']
    data = read(SOURCE)
    validate(
        data,
        samples
    )
    reviewed = ROOT / 'benchmarks/h4-reviewed.json'
    reference = read(reviewed)
    baseline = POSE / 'benchmarks/fp32-baseline.json'
    if reference['source_sha256'] != digest(SOURCE) or read(baseline)['engine_sha256'] != digest(ENGINE):
        raise ValueError('Input identity mismatch')
    sources = [SOURCE, CASES, reviewed, baseline, ENGINE, RUNNER, Path(__file__).resolve(),
               POSE / 'src/reference.cpp', POSE / 'apps/verify_fp32.cpp']
    sources.extend(ROOT / 'scripts' / name for name in
                   ['detector_reference.py', 'evaluate_h4.py', 'validate_int8.py', 'h4_engines.py'])
    sources.extend(Path(s['image']) for s in samples)
    targets = {}
    for sample, frame in zip(
        samples,
        data['frames']
    ):
        for i, hand in enumerate(frame['hands']):
            if not hand['ignore']:
                key = f"{sample['id']}/{i + 1}"
                targets[key] = {'image': sample['image'], 'crops': {'manual': hand['box']}}
    for mode in MODES:
        base = FOLDERS[mode]
        marker = base / ('fp16-complete.json' if mode == 'fp16' else 'complete.json')
        files = read(marker)['outputs_sha256' if mode == 'fp16' else 'files']
        verify_hashes(
            base,
            files
        )
        sources.extend([marker, engine(mode)])
        folder = base / ('fp16-tensor' if mode == 'fp16' else 'tensor')
        for sample, frame in zip(
            samples,
            data['frames']
        ):
            boxes, scores = load_raw(
                folder,
                sample['id']
            )
            det = postprocess(
                boxes,
                scores,
                sample['ratio']
            )
            det[:, [0, 2]] = det[:, [0, 2]].clip(
                0,
                sample['width']
            )
            det[:, [1, 3]] = det[:, [1, 3]].clip(
                0,
                sample['height']
            )
            for key, detection in matched(
                frame,
                det.tolist()
            ):
                targets[key]['crops'][mode] = detection
        missing = sorted(k for k, v in targets.items() if mode not in v['crops'])
        if missing != sorted(reference['results'][mode]['missing']):
            raise ValueError('GT pairing mismatch ' + mode)
    rows = []
    for key, target in targets.items():
        for mode, box in target['crops'].items():
            rows.append({'id': key.replace(
                '/',
                '_'
            ) + '_' + mode, 'target': key, 'mode': mode,
                         'image': target['image'], 'tensor': '', 'bbox': box[:4],
                         'detection_score': box[4] if mode != 'manual' else -1})
    if len(rows) != 92 + 55 + 58 + 59:
        raise ValueError('ROI count mismatch')
    OUT.mkdir()
    write_json(
        MANIFEST,
        {'samples': rows}
    )
    sources.append(MANIFEST)
    write_json(
        OUT / 'input-lock.json',
        {str(p): digest(p) for p in sources}
    )
    print(len(rows))


def run():
    lock = read(OUT / 'input-lock.json')
    verify(lock)
    raw = OUT / 'raw'
    raw.mkdir()
    with (OUT / 'pose.log').open('x') as log:
        subprocess.run(
            [str(RUNNER), str(ENGINE), str(MANIFEST), str(raw), 'image'],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True
        )
    verify(lock)


if __name__ == '__main__':
    if sys.argv[1:] == ['prepare']:
        prepare()
    elif sys.argv[1:] == ['run']:
        run()
    else:
        raise SystemExit('prepare|run')
