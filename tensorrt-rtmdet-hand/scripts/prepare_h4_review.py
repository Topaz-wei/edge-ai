# 将独立预标注、原图和冻结输出打包为本地审核页。原图仅写入忽略目录。
import base64
import csv
import json
from pathlib import Path

import numpy as np

from detector_reference import ROOT, digest, postprocess, write_json
from h4_engines import OUT, FOLDERS, engine
from run_selective_fp16 import CASES, read
from run_range_intervention import verify
from validate_int8 import load_raw, verify_hashes


def main():
    verify(read(ROOT / 'experiments/h3_selective_fp16/input-lock.json'))
    samples = read(CASES)['samples']
    rows = list(csv.DictReader((ROOT / 'annotations/h4-draft.csv').read_text().splitlines()))
    assert len(samples) == len(rows) == 46
    frames = []
    images = []
    for sample, row in zip(
        samples,
        rows
    ):
        assert sample['id'] == 'DEV%04d' % int(row['id'])
        assert (sample['width'], sample['height']) == (360, 640)
        path = Path(sample['image'])
        images.append(base64.b64encode(path.read_bytes()).decode())
        hands = []
        for role in ['primary', 'secondary', 'passenger']:
            if not row[role]:
                continue
            coords = [int(value) for value in row[role].split()]
            hands.append({'box': coords, 'ignore': role == 'passenger',
                          'occluded': role == 'passenger' or (role == 'secondary' and int(row['id']) in [17,18,19,33,45,46]),
                          'truncated': coords[2] == 360, 'difficult': role == 'passenger'})
        frames.append({'id': sample['id'], 'sha256': digest(path), 'hands': hands, 'reviewed': False})
    predictions = frozen_predictions(samples)
    bundle = {'frames': frames, 'predictions': predictions}
    write_json(
        OUT / 'draft.json',
        bundle
    )
    template = (ROOT / 'scripts/h4_review.html').read_text()
    code = (ROOT / 'scripts/h4_metrics.js').read_text()
    html = template.replace(
        '/*METRICS*/',
        code
    ).replace(
        '/*DATA*/',
        json.dumps({**bundle, 'images': images})
    )
    (OUT / 'review.html').write_text(html)


def frozen_predictions(samples):
    predictions = {}
    for mode in ['ort'] + list(FOLDERS):
        if mode != 'ort':
            engine(mode)
            base = FOLDERS[mode]
            if mode == 'fp16':
                verify_hashes(
                    base,
                    read(base / 'fp16-complete.json')['outputs_sha256']
                )
                folder = base / 'fp16-tensor'
            else:
                verify_hashes(
                    base,
                    read(base / 'complete.json')['files']
                )
                folder = base / 'tensor'
        predictions[mode] = []
        for sample in samples:
            name = sample['id']
            if mode == 'ort':
                with np.load(ROOT / 'validation/h0' / (name + '.npz')) as ref:
                    boxes = ref['boxes'].reshape((-1, 4))
                    scores = ref['scores'].flatten()
            else:
                boxes, scores = load_raw(
                    folder,
                    name
                )
            # 采用已冻结的 NMS 前置分数下限，业务阈值在评估时单独应用。
            det = postprocess(
                boxes,
                scores,
                sample['ratio'],
                threshold=.05
            )
            det[:, [0, 2]] = det[:, [0, 2]].clip(
                0,
                360
            )
            det[:, [1, 3]] = det[:, [1, 3]].clip(
                0,
                640
            )
            predictions[mode].append(det.tolist())
    return predictions


if __name__ == '__main__':
    main()
