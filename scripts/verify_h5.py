"""核对 H5 同帧双检测结果与 H4.3 单独推理输出，统计人框关联覆盖。"""
from collections import Counter
from pathlib import Path
import hashlib
import json

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HAND = ROOT / 'tensorrt-rtmdet-hand'
H4 = HAND / 'experiments/h4_pose'
H5 = HAND / 'experiments/h5'
CASES = HAND / 'validation/h0/cases.json'


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_mode(
    mode,
    frames,
    manifest,
    hashes
):
    expected = {}
    for index, row in enumerate(manifest):
        if row['mode'] == mode:
            expected.setdefault(
                row['target'].split('/')[0],
                []
            ).append((index, row))
    people = Counter()
    owners = Counter()
    zero_hands = 0
    without_person = 0
    errors = []
    for frame in frames:
        persons = frame['people']
        people[len(persons)] += 1
        hands = frame['hands']
        zero_hands += int(not hands)
        if not persons:
            without_person += len(hands)
        pending = expected.pop(
            frame['id'],
            []
        )
        for hand in hands:
            box = hand['bbox']
            center_x = (box[0] + box[2]) / 2
            center_y = (box[1] + box[3]) / 2
            candidates = [i for i, (x, y, r, b, _) in enumerate(persons)
                          if x <= center_x < r and y <= center_y < b]
            if candidates != hand['person_candidates']:
                raise ValueError('Association mismatch ' + frame['id'])
            owners[len(candidates)] += 1
            matches = [(i, row) for i, row in pending if np.allclose(
                row['bbox'] + [row['detection_score']],
                box + [hand['score']],
                rtol=0,
                atol=1e-6
            )]
            if len(matches) != 1:
                raise ValueError('Hand mismatch ' + frame['id'])
            pending.remove(matches[0])
            index, row = matches[0]
            name = f'b1_{index}_decoded.bin'
            path = H4 / 'raw' / name
            if digest(path) != hashes[name]:
                raise ValueError(name)
            reference = np.fromfile(
                path,
                dtype=np.float64
            ).reshape((21, 6))[:, 2:]
            actual = np.asarray(hand['keypoints'])
            if actual.shape != (21, 4) or not np.allclose(
                actual,
                reference,
                rtol=0,
                atol=1e-6
            ):
                raise ValueError('Pose mismatch ' + row['target'])
            errors.append(float(np.abs(actual - reference).max()))
        if pending:
            raise ValueError('Missing hand ' + frame['id'])
    if expected or not errors:
        raise ValueError(mode)
    return {'frames': len(frames), 'person_count_histogram': dict(people),
            'frames_without_hands': zero_hands, 'hands': len(errors),
            'hands_in_frames_without_people': without_person,
            'candidate_count_histogram': dict(owners), 'max_abs_pose_delta': max(errors)}


def main():
    summary = read(HAND / 'benchmarks/h4-pose.json')
    if (digest(H4 / 'raw/complete.json') != summary['complete_sha256']
            or digest(H4 / 'input-lock.json') != summary['input_lock_sha256']):
        raise ValueError('H4.3 identity mismatch')
    lock = read(H4 / 'input-lock.json')
    for name, value in lock.items():
        if digest(Path(name)) != value:
            raise ValueError(name)
    hashes = {r['path']: r['sha256'] for r in read(H4 / 'raw/complete.json')['files']}
    ids = [s['id'] for s in read(CASES)['samples']]
    manifest = read(H4 / 'cases.json')['samples']
    results = {}
    sources = [ROOT / 'build-h5/edge_hand_pose', ROOT / 'video-pipeline/apps/hand_pose.cpp',
               ROOT / 'tensorrt-yolo/debug/trial007_sub_model22/yolov8m_int8.plan',
               HAND / 'engines/rtmdet_hand_fp16.engine',
               HAND / 'experiments/h3_selective_fp16/backbone/model.engine',
               ROOT / 'tensorrt-rtmpose-hand/engines/rtmpose_hand_fp32.engine',
               H4 / 'input-lock.json', H4 / 'raw/complete.json', Path(__file__).resolve()]
    baseline_people = None
    for mode in ['fp16', 'backbone']:
        path = H5 / (mode + '.json')
        sources.append(path)
        data = read(path)
        frames = data['frames']
        if data['complete'] != 1 or [f['id'] for f in frames] != ids:
            raise ValueError('Frame order mismatch')
        people = [f['people'] for f in frames]
        if baseline_people is not None and baseline_people != people:
            raise ValueError('Person branch changed')
        baseline_people = people
        results[mode] = verify_mode(
            mode,
            frames,
            manifest,
            hashes
        )
    report = {'results': results, 'validation_used': False,
              'sha256': {str(path.relative_to(ROOT)): digest(path) for path in sources}}
    (HAND / 'benchmarks/h5-offline.json').write_text(json.dumps(
        report,
        indent=2
    ) + '\n')
    print(results)


if __name__ == '__main__':
    main()
