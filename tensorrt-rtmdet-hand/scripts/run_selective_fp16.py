# 本文件冻结模块拓扑与来源，顺序执行 Selective FP16 构建和46张开发图双路径验证。
import json
import subprocess
import sys
from pathlib import Path

import onnx

from detector_reference import ROOT, digest, write_json
from run_range_intervention import verify
from validate_int8 import verify_hashes

OUT = ROOT / 'experiments/h3_selective_fp16'
HISTORY = ROOT / 'experiments/h3_2_d_range_intervention'
BUILDER = ROOT.parent / 'build-selective/tensorrt-rtmdet-hand/rtmdet_selective_fp16'
RUNNER = ROOT.parent / 'build-shared/tensorrt-rtmdet-hand/rtmdet_offline'
CASES = ROOT / 'validation/h0/cases.json'
MODES = ['d2_repeat', 'stem_stage1', 'backbone', 'neck', 'head', 'fp16_control']


def read(path):
    return json.loads(path.read_text())


def module_plan(model):
    # 沿依赖关系收集完整祖先，不把并行分支误当成顺序区间。
    nodes = {node.name: node for node in model.graph.node}
    producers = {name: node.name for node in model.graph.node for name in node.output}

    def ancestors(outputs):
        result = set()
        pending = list(outputs)
        while pending:
            name = producers.get(pending.pop())
            if name is not None and name not in result:
                result.add(name)
                pending.extend(nodes[name].input)
        return result

    early = ancestors(['752'])
    backbone = ancestors(['811', '870', '923'])
    neck = ancestors(['1001', '1039', '1077']) - backbone
    head = set(nodes) - backbone - neck
    if not early < backbone or len(backbone | neck | head) != len(nodes):
        raise ValueError('Invalid module partition')
    if any(nodes[name].op_type == 'Conv' for name in head) is False:
        raise ValueError('Missing head convolutions')
    groups = {'d2_repeat': set(), 'stem_stage1': early, 'backbone': backbone,
              'neck': neck, 'head': head, 'fp16_control': set()}
    # 仅布局/索引节点不设置计算精度；其上下游计算输出受约束，另外审计实际边界。
    layout_ops = {'Transpose', 'Reshape', 'Unsqueeze', 'Gather'}
    decode = ancestors(['1442', '1415']) - ancestors(['1118', '1154', '1190', '1137', '1173', '1209'])
    result = {}
    for mode, names in groups.items():
        ordered = [node for node in model.graph.node if node.name in names]
        inputs = sorted({name for node in ordered for name in node.input
                         if name in producers and producers[name] not in names})
        outputs = sorted({name for node in ordered for name in node.output
                          if any(name in other.input and other.name not in names for other in model.graph.node)
                          or name in {'1442', '1415'}})
        result[mode] = {
            'nodes': [node.name for node in ordered],
            'input_boundaries': inputs,
            'output_boundaries': outputs,
            'layout_nodes_without_compute_constraint': [node.name for node in ordered if node.op_type in layout_ops],
            'constraints': [{'name': node.name, 'op': node.op_type,
                             'precision': 'fp32' if node.name in decode else 'fp16'}
                            for node in ordered if node.op_type not in layout_ops],
        }
    return result


def prepare():
    if (OUT / 'input-lock.json').exists():
        raise ValueError('Preserve existing source lock')
    # 公共 Builder 的本轮扩展用改动前快照核验历史来源，不改写旧锁。
    historical = read(HISTORY / 'input-lock.json')
    checks = []
    for filename, expected in historical.items():
        path = Path(filename)
        if path in [ROOT.parent / 'trt-runtime/src/builder.cpp',
                    ROOT.parent / 'trt-runtime/include/edge/trt/builder.hpp']:
            path = OUT / 'source_before' / path.name
        if digest(path) != expected:
            raise ValueError('Historical source mismatch: ' + filename)
        checks.append({'original': filename, 'verified': str(path), 'sha256': expected})
    for mode in ['d1', 'd2']:
        verify_hashes(
            HISTORY / mode,
            read(HISTORY / mode / 'complete.json')['files']
        )
    write_json(
        OUT / 'historical-source-check.json',
        checks
    )
    base = read(HISTORY / 'd2/config.json')
    model = onnx.load(base['onnx'])
    plan = module_plan(model)
    write_json(
        OUT / 'module-plan.json',
        plan
    )
    sources = [BUILDER, RUNNER, CASES, Path(__file__).resolve(),
               ROOT / 'apps/build_selective_fp16.cpp', ROOT / 'scripts/analyze_selective_fp16.py',
               ROOT.parent / 'trt-runtime/src/builder.cpp', ROOT.parent / 'trt-runtime/include/edge/trt/builder.hpp',
               OUT / 'source_before/builder.cpp', OUT / 'source_before/builder.hpp',
               OUT / 'module-plan.json', OUT / 'historical-source-check.json',
               HISTORY / 'd2/config.json', HISTORY / 'd2/complete.json',
               Path(base['onnx']), Path(base['cache'])]
    for name in ['detector_reference.py', 'validate_int8.py', 'validate_stages.py', 'branch_metrics.py',
                 'analyze_range_intervention.py', 'network_range_inventory.py', 'run_range_intervention.py']:
        sources.append(ROOT / 'scripts' / name)
    for mode in MODES:
        folder = OUT / mode
        folder.mkdir(exist_ok=False)
        config = {**base, 'mode': mode, 'constraints': plan[mode]['constraints'],
                  'ranges': [] if mode == 'fp16_control' else base['ranges'],
                  'precision': 'fp16' if mode == 'fp16_control' else 'int8',
                  'input_boundary_policy': 'Upstream producers unchanged; record incoming quantization.'}
        write_json(
            folder / 'config.json',
            config
        )
        sources.append(folder / 'config.json')
    for sample in read(CASES)['samples']:
        sources.extend([Path(sample['image']), Path(sample['tensor']),
                        ROOT / 'validation/h0' / (sample['id'] + '.npz')])
    for root, marker in [(ROOT / 'validation/h0', 'complete.json'),
                         (ROOT / 'validation/h1-h2', 'fp16-complete.json')]:
        completion = read(root / marker)
        verify_hashes(
            root,
            completion['outputs_sha256']
        )
        sources.append(root / marker)
        sources.extend(root / name for name in completion['outputs_sha256'])
    sources.extend(path for path in (HISTORY / 'd2').rglob('*') if path.is_file())
    sources.append(ROOT / 'validation/h1-h2/fp16-layers.json')
    write_json(
        OUT / 'input-lock.json',
        {str(path.resolve()): digest(path) for path in sources}
    )
    print({mode: len(plan[mode]['constraints']) for mode in MODES}, flush=True)


def run(mode):
    verify(read(OUT / 'input-lock.json'))
    folder = OUT / mode
    if (folder / 'build.log').exists() or (folder / 'complete.json').exists():
        raise ValueError('Preserve previous attempt; archive failed attempt explicitly before retry')
    with (folder / 'build.log').open('x') as log:
        subprocess.run(
            [str(BUILDER), str(folder / 'config.json'), str(folder)],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True
        )
    meta = read(folder / 'build-meta.json')
    if meta['cache_writes'] or meta['batch_requests'] or (mode != 'fp16_control' and not meta['cache_reads']):
        raise ValueError('Calibration contract failed')
    for route in ['tensor', 'image']:
        with (folder / (route + '.log')).open('x') as log:
            subprocess.run(
                [str(RUNNER), 'run', str(folder / 'model.engine'), str(CASES), route, str(folder / route)],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True
            )
    verify(read(OUT / 'input-lock.json'))
    write_json(
        folder / 'complete.json',
        {'input_lock_sha256': digest(OUT / 'input-lock.json'), 'development_images': 46,
         'files': {str(path.relative_to(folder)): digest(path) for path in folder.rglob('*') if path.is_file()}}
    )
    print(mode + ': build and two inference paths complete', flush=True)


if __name__ == '__main__':
    if len(sys.argv) != 2 or sys.argv[1] not in ['prepare', 'all'] + MODES:
        raise SystemExit('Usage: run_selective_fp16.py prepare|all|' + '|'.join(MODES))
    if sys.argv[1] == 'prepare':
        prepare()
    elif sys.argv[1] == 'all':
        for mode in MODES:
            run(mode)
    else:
        run(sys.argv[1])
