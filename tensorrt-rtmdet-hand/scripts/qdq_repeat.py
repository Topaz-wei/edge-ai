# 针对重建 D2 的 1524 边界追加对照，并检查两处出口的联合影响。
import onnx
import numpy as np
import qdq_sensitivity as study
from detector_reference import ROOT, digest, write_json
from run_range_intervention import verify
from run_selective_fp16 import CASES, read


def main():
    lock = read(study.BASE / 'input-lock.json')
    verify(lock)
    study.OUT = ROOT / 'experiments/h3_qdq_paired'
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
    # 重建 D2 的 1524 可见 INT8，补做该边界的配对对照。
    study.RANGES['1524'] = next(row['R'] for row in study.CONFIG['ranges'] if row['name'] == '1524')
    for label, a, w in [
        ('omit_pair_127', set(acts) - {'710', '752'}, set(weights)),
        ('omit_pair_128', set(study.RANGES) - {'710', '752'}, set(weights)),
        ('only_1524', {'1524'}, set()),
        ('all_128_a', set(study.RANGES), set()),
        ('all_128_aw', set(study.RANGES), set(weights))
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
        ROOT / 'benchmarks/h3-qdq-repeat.json',
        results
    )
    write_json(
        study.OUT / 'complete.json',
        {p.name: digest(p) for p in study.OUT.iterdir()}
    )


if __name__ == '__main__':
    main()
