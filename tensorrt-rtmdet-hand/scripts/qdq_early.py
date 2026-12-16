# 在浮点基线上单独加入早期边界，并在全网模拟中逐个撤掉相同边界。
import onnx
import numpy as np
import qdq_sensitivity as study
from detector_reference import ROOT, digest, write_json
from run_range_intervention import verify
from run_selective_fp16 import CASES, read


def main():
    lock = read(study.BASE / 'input-lock.json')
    verify(lock)
    study.OUT = ROOT / 'experiments/h3_qdq_early'
    study.OUT.mkdir()
    acts, weights = study.partition(onnx.load(str(study.MODEL)))
    samples = []
    for sample in read(CASES)['samples']:
        with np.load(ROOT / 'validation/h0' / (sample['id'] + '.npz')) as ref:
            tensor = np.fromfile(
                sample['tensor'],
                dtype=np.float32
            ).reshape((1, 3, 320, 320))
            samples.append((sample, tensor, ref['decoded'], ref['scores'].flatten(), ref['boxes'].reshape((-1, 4))))
    results = {}
    for name, group in acts.items():
        if group not in ['stem', 'stage1']:
            continue
        for label, a, w in [
            ('only_' + name, {name}, set()),
            ('omit_' + name, set(acts) - {name}, set(weights))
        ]:
            graph = study.simulate(
                onnx.load(str(study.MODEL)),
                a,
                w
            )
            results[label] = study.evaluate(
                graph,
                samples,
                label
            )
    verify(lock)
    write_json(
        ROOT / 'benchmarks/h3-qdq-early.json',
        results
    )
    write_json(
        study.OUT / 'complete.json',
        {p.name: digest(p) for p in study.OUT.iterdir()}
    )


if __name__ == '__main__':
    main()
