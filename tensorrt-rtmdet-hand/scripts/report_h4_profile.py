# H4.1-B 对齐 Inspector 和逐层计时，按执行层、逻辑模块和格式转换汇总。
from collections import Counter, defaultdict
from pathlib import Path
import re
from statistics import median

import onnx

from detector_reference import ROOT, digest, write_json
from profile_h4 import DEST
from run_range_intervention import verify
from run_selective_fp16 import read, OUT
from validate_int8 import verify_hashes


def mapping():
    plan = read(OUT / 'module-plan.json')
    modules = {name: group for group in ['backbone', 'neck', 'head'] for name in plan[group]['nodes']}
    model = onnx.load(str(ROOT / 'models/rtmdet_hand_pre_nms.onnx'))
    outputs = {name: modules[node.name] for node in model.graph.node for name in node.output}
    return modules, outputs


def module(
    name,
    modules,
    outputs
):
    # Reformat 按名字中指向的算子归类，纯复制按源张量生产者归类。
    groups = {modules[token] for token in re.findall(
        r'[A-Za-z]+_\d+',
        name
    ) if token in modules}
    if len(groups) == 1:
        return groups.pop()
    if name.endswith(' copy'):
        return outputs.get(
            name.split()[0],
            'other'
        )
    return 'other'


def dtype(tensor):
    return re.search(
        'FP16|INT8|FP32',
        tensor['Format/Datatype'].upper()
    )[0]


def category(layer):
    if layer['LayerType'] == 'Reformat':
        return 'reformat'
    if layer.get('ParameterType') == 'Convolution':
        if layer.get(
            'Groups',
            1
        ) > 1 and layer['Groups'] == layer['Inputs'][0]['Dimensions'][1]:
            return 'depthwise'
        return 'conv'
    if layer['LayerType'] == 'PointWiseV2':
        return 'pointwise'
    return 'other'


def summarize(
    run,
    modules,
    outputs
):
    label = run['label']
    log = (DEST / (label + '.log')).read_text()
    if '&&&& PASSED' not in log or 'Separate profiling: Enabled' not in log:
        raise ValueError(label)
    profile = read(DEST / (label + '.profile.json'))
    layers = read(DEST / (label + '.layers.json'))['Layers']
    lookup = {row['Name']: row for row in layers}
    names = [row['name'] for row in profile[1:]]
    if len(lookup) != len(layers) or len(names) != len(layers) or set(names) != set(lookup):
        raise ValueError('Layer identity mismatch ' + label)
    timing = read(DEST / (label + '.times.json'))
    result = {
        'sample': run['sample'], 'iterations': profile[0]['count'],
        'qps': float(re.search(
            r'Throughput: ([\d.]+) qps',
            log
        )[1]),
        'compute_p50_ms': median(row['computeMs'] for row in timing),
        'unstable': 'GPU compute time is unstable' in log
    }
    totals = defaultdict(float)
    counts = Counter()
    details = {}
    for row in profile[1:]:
        name = row['name']
        layer = lookup[name]
        group = module(
            name,
            modules,
            outputs
        )
        kind = category(layer)
        tags = ['total', kind, 'module_' + group, group + '_' + kind]
        if kind == 'reformat':
            tags.append(dtype(layer['Inputs'][0]) + '_to_' + dtype(layer['Outputs'][0]))
        if kind in ['conv', 'depthwise']:
            tags.append(kind + '_' + layer['Weights']['Type'])
        for tag in tags:
            counts[tag] += 1
            totals[tag] += row['averageMs']
        details[name] = {'ms': row['averageMs'], 'module': group, 'kind': kind}
    result['ms'] = dict(totals)
    result['counts'] = dict(counts)
    result['reformat_percent'] = 100 * totals['reformat'] / totals['total']
    return result, details


def main():
    verify_hashes(
        DEST,
        read(DEST / 'complete.json')
    )
    manifest = read(DEST / 'manifest.json')
    verify(manifest['sources'])
    modules, outputs = mapping()
    runs = defaultdict(list)
    details = defaultdict(list)
    for run in manifest['runs']:
        mode = run['mode']
        result, layers = summarize(
            run,
            modules,
            outputs
        )
        runs[mode].append(result)
        details[mode].append(layers)
    summary = {}
    for mode, rows in runs.items():
        if len(rows) != 3 or any(row['counts'] != rows[0]['counts'] for row in rows):
            raise ValueError('Unexpected repeat ' + mode)
        baseline = details[mode][0]
        ranking = [{'name': name, **info, 'ms': median(d[name]['ms'] for d in details[mode])}
                   for name, info in baseline.items()]
        ranking.sort(key=lambda item: -item['ms'])
        summary[mode] = {
            'median_ms': {k: median(row['ms'][k] for row in rows) for k in rows[0]['ms']},
            'qps': median(row['qps'] for row in rows),
            'reformat_percent': median(row['reformat_percent'] for row in rows),
            'top20': ranking[:20], 'runs': rows
        }
    write_json(
        ROOT / 'benchmarks/h4-profile.json',
        {'summary': summary, 'complete_sha256': digest(DEST / 'complete.json'),
                'analysis_sha256': digest(Path(__file__))}
    )


if __name__ == '__main__':
    main()
