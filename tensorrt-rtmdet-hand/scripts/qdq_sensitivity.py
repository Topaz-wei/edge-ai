# 在 opset 11 图中插入激活 Q/DQ，按输出通道离线模拟卷积权重，评估末端检测。
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper

from detector_reference import ROOT, digest, postprocess, write_json
from run_selective_fp16 import CASES
from run_selective_fp16 import OUT as BASE, read
from run_range_intervention import verify
from validate_stages import match
from validate_int8 import summarize
from analyze_selective_fp16 import gate_passed

OUT = ROOT / 'experiments/h3_qdq_sensitivity'
CONFIG = read(BASE / 'd2_repeat/config.json')
PLAN = read(BASE / 'module-plan.json')
RANGES = {r['name']: r['R'] for r in CONFIG['ranges'] if r['name'] != '1524'}
MODEL = Path(CONFIG['onnx'])
GROUPS = ['stem', 'stage1', 'stage2', 'stage3', 'stage4', 'neck', 'head']


def partition(model):
    groups = {}
    for label in ['backbone', 'neck', 'head']:
        for name in PLAN[label]['nodes']:
            groups[name] = label
    index = 0
    for node in model.graph.node:
        if groups[node.name] == 'backbone':
            groups[node.name] = GROUPS[index]
            if node.output[0] in ['710', '752', '811', '870', '923']:
                index += 1
    assert index == 5
    owners = {'input': 'stem'}
    weights = {}
    for node in model.graph.node:
        for name in node.output:
            owners[name] = groups[node.name]
        if node.op_type == 'Conv':
            weights[node.input[1]] = groups[node.name]
    assert len(weights) == 123 and len(RANGES) == 127
    return {name: owners[name] for name in RANGES}, weights


def simulate(model, activations, weights):
    # opset 11 的 Q/DQ 使用标量 scale。权重直接写回反量化后的 FP32 值，偏置保持原值。
    for item in model.graph.initializer:
        if item.name in weights:
            data = numpy_helper.to_array(item)
            scale = np.abs(data).max(
                axis=(1, 2, 3),
                keepdims=True
            ) / 127
            scale[scale == 0] = 1
            values = np.clip(
                np.rint(data / scale),
                -128,
                127
            ) * scale
            item.CopyFrom(numpy_helper.from_array(
                values,
                item.name
            ))
    nodes = list(model.graph.node)
    del model.graph.node[:]
    inserted = set()
    for node in nodes:
        for i, name in enumerate(node.input):
            if name not in activations:
                continue
            prefix = 'probe_' + name
            if name not in inserted:
                scale = prefix + '_scale'
                zero = prefix + '_zero'
                model.graph.initializer.extend([
                    numpy_helper.from_array(
                        np.asarray(
                            RANGES[name] / 127,
                            dtype=np.float32
                        ),
                        scale
                    ),
                    numpy_helper.from_array(
                        np.asarray(
                            0,
                            dtype=np.int8
                        ),
                        zero
                    )
                ])
                model.graph.node.extend([
                    helper.make_node(
                        'QuantizeLinear',
                        [name, scale, zero],
                        [prefix + '_q']
                    ),
                    helper.make_node(
                        'DequantizeLinear',
                        [prefix + '_q', scale, zero],
                        [prefix]
                    )
                ])
                inserted.add(name)
            node.input[i] = prefix
        model.graph.node.append(node)
    assert inserted == activations
    onnx.checker.check_model(model)
    return model.SerializeToString()


def evaluate(graph, samples, label):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(
        graph,
        opts,
        providers=['CPUExecutionProvider']
    )
    rows = []
    errors = []
    raw = []
    for sample, tensor, ref, scores, boxes in samples:
        b, s = session.run(
            ['1442', '1415'],
            {'input': tensor}
        )
        b = b.reshape((-1, 4))
        s = s.flatten()
        assert np.isfinite(b).all() and np.isfinite(s).all()
        raw.append(np.column_stack([b, s]))
        det = postprocess(
            b,
            s,
            sample['ratio']
        )
        row = match(
            ref,
            det,
            max(
                sample['width'],
                sample['height']
            )
        )
        mask = scores > np.float32(.3)
        row['sample_id'] = sample['id']
        row['anchor_threshold_flips'] = int(np.sum(mask != (s > np.float32(.3))))
        rows.append(row)
        diff = b[mask] - boxes[mask]
        centers = np.linalg.norm(
            (diff[:, :2] + diff[:, 2:]) / 2,
            axis=1
        )
        errors.append(np.column_stack([np.abs(s[mask] - scores[mask]), centers]))
    result = summarize(rows)
    values = np.concatenate(errors)
    assert len(values) == 575 and len(rows) == 46 and result['reference_boxes'] == 55
    result['score_mae'], result['center_px'] = values.mean(
        axis=0,
        dtype=np.float64
    ).tolist()
    result['matched'] = 55 - result['missing']
    result['gate'] = gate_passed(
        result,
        CONFIG['gate']
    )
    np.save(
        OUT / (label + '.npy'),
        np.array(raw)
    )
    write_json(
        OUT / (label + '.json'),
        rows
    )
    return result


def main():
    verify(read(BASE / 'input-lock.json'))
    assert digest(MODEL) == CONFIG['onnx_sha256']
    acts, weights = partition(onnx.load(str(MODEL)))
    samples = []
    for sample in read(CASES)['samples']:
        with np.load(ROOT / 'validation/h0' / (sample['id'] + '.npz')) as ref:
            tensor = np.fromfile(
                sample['tensor'],
                dtype=np.float32
            ).reshape((1, 3, 320, 320))
            samples.append((sample, tensor, ref['decoded'], ref['scores'].flatten(), ref['boxes'].reshape((-1, 4))))
    OUT.mkdir()
    results = {}
    groups = set(GROUPS)
    cases = {'float': set(), 'all': groups, 'early': {'stem', 'stage1'}, 'backbone': groups - {'neck', 'head'}}
    cases.update({key: {key} for key in GROUPS})
    cases.update({'except_' + key: groups - {key} for key in GROUPS})
    for key, selected in cases.items():
        for mode in (['aw'] if not selected or key.startswith('except_') else ['a', 'w', 'aw']):
            label = key + '_' + mode
            a = {n for n in acts if acts[n] in selected and 'a' in mode}
            w = {n for n in weights if weights[n] in selected and 'w' in mode}
            graph = simulate(
                onnx.load(str(MODEL)),
                a,
                w
            )
            row = evaluate(
                graph,
                samples,
                label
            )
            if not selected and not row['gate']:
                raise ValueError('Float control failed')
            results[label] = {**row, 'activations': len(a), 'weights': len(w)}
            print(
                label,
                row['matched'],
                row['extra'],
                round(
                    row['score_mae'],
                    5
                ),
                round(
                    row['center_px'],
                    4
                ),
                flush=True
            )
    verify(read(BASE / 'input-lock.json'))
    report = {'ort': ort.__version__, 'onnx': onnx.__version__, 'script': digest(Path(__file__)),
              'input_lock': digest(BASE / 'input-lock.json'), 'activation_groups': acts, 'weight_groups': weights,
              'summary': results, 'validation_used': False}
    write_json(
        ROOT / 'benchmarks/h3-qdq-sensitivity.json',
        report
    )
    write_json(
        OUT / 'complete.json',
        {p.name: digest(p) for p in OUT.iterdir()}
    )


if __name__ == '__main__':
    main()
