# 关联 ONNX、cache 与 Inspector；只将有证据的逻辑 INT8 边界纳入全网络审计。
import json
from pathlib import Path
import onnx
from detector_reference import ROOT, digest, write_json
from range_metrics import decode_scale

OUT = ROOT / 'experiments/h3_2_c2_range_audit'
MODEL = ROOT / 'models/rtmdet_hand_pre_nms.onnx'


def safe_reformat_alias(left, right, shapes):
    known = [item for item in [left, right] if item['Name'] in shapes]
    return (len(known) == 1 and left['Dimensions'] == right['Dimensions']
            and known[0]['Dimensions'] == shapes[known[0]['Name']])


def read_cache(path):
    lines = path.read_text().splitlines()
    return {name: decode_scale(value) for name, value in (line.rsplit(': ', 1) for line in lines[1:])}


def main():
    if (OUT / 'manifest.json').exists():
        raise ValueError('Inventory exists; preserve provenance')
    OUT.mkdir(parents=True, exist_ok=True)
    model = onnx.shape_inference.infer_shapes(onnx.load(str(MODEL)))
    values = {v.name: v for v in list(model.graph.input) + list(model.graph.value_info) + list(model.graph.output)}
    shapes = {name: [d.dim_value for d in value.type.tensor_type.shape.dim] for name, value in values.items()}
    producers = {name: (i, n.name, n.op_type) for i, n in enumerate(model.graph.node) for name in n.output}
    consumers = {}
    for node in model.graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node.name)
    sources = [MODEL, ROOT / 'configs/rtmdet_hand_reference.json', Path(__file__).resolve()]
    caches, inspectors, evidence = {}, {}, {}
    for mode, folder, engine in [('entropy', 'h3-int8', 'rtmdet_hand_int8_fp16.engine'), ('minmax', 'h3-minmax', 'rtmdet_hand_int8_minmax_fp16.engine')]:
        cache = ROOT / 'validation' / folder / 'rtmdet_hand_int8.cache'
        inspector = ROOT / 'engines' / (engine + '.layers.json')
        sources.extend([cache, inspector, ROOT / 'engines' / engine])
        caches[mode] = read_cache(cache)
        inspectors[mode] = json.loads(inspector.read_text())['Layers']
        evidence[mode] = {}
        for layer in inspectors[mode]:
            for direction in ['Inputs', 'Outputs']:
                for tensor in layer.get(direction, []):
                    evidence[mode].setdefault(tensor['Name'], []).append({'layer': layer['Name'], 'direction': direction, 'shape': tensor['Dimensions'], 'format': tensor.get('Format/Datatype', '')})
    # 仅通过同形、单输入单输出 Reformat 传播逻辑身份，不猜测融合内部 Tensor。
    aliases = {name: {name} for name in values}
    changed = True
    while changed:
        changed = False
        for layer in inspectors['entropy']:
            inputs, outputs = layer.get('Inputs', []), layer.get('Outputs', [])
            if layer.get('LayerType') != 'Reformat' or len(inputs) != 1 or len(outputs) != 1 or not safe_reformat_alias(inputs[0], outputs[0], shapes):
                continue
            left, right = inputs[0]['Name'], outputs[0]['Name']
            for group in aliases.values():
                if (left in group or right in group) and not {left, right}.issubset(group):
                    group.update([left, right])
                    changed = True
    landmarks = [('710', 'Stem'), ('752', 'Stage1'), ('811', 'Stage2'), ('870', 'Stage3'), ('923', 'Stage4'), ('1101', 'Neck'), ('1207', 'Head')]
    bounds = [(producers[name][0], label) for name, label in landmarks]
    names = sorted(set(values) | set(caches['entropy']) | set(caches['minmax']) | set(evidence['entropy']))
    inventory, mapping = [], []
    for name in names:
        value = values.get(name)
        shape = [d.dim_value for d in value.type.tensor_type.shape.dim] if value is not None else None
        index, producer, operation = producers.get(name, (-1, None, None))
        module = 'Input' if name == 'input' else next((label for bound, label in bounds if 0 <= index <= bound), 'Decode/Other')
        related = [item for alias in aliases.get(name, {name}) for item in evidence['entropy'].get(alias, []) if shape is None or item['shape'] == shape]
        direct = [item for item in evidence['entropy'].get(name, []) if shape is None or item['shape'] == shape]
        int8 = any('INT8' in item['format'].upper() for item in related)
        status = 'confirmed_int8' if int8 else ('non_int8' if direct else 'unresolved')
        eligible = bool(int8 and value is not None and name in caches['entropy'] and shape and len(shape) == 4 and shape[0] == 1 and all(d > 0 for d in shape) and value.type.tensor_type.elem_type == onnx.TensorProto.FLOAT)
        item = {'tensor': name, 'shape': shape, 'module': module, 'producer': producer, 'op': operation, 'consumers': consumers.get(name, []),
                'entropy_scale': caches['entropy'].get(name), 'minmax_scale': caches['minmax'].get(name),
                'status': status, 'audit': eligible, 'onnx_value': value is not None}
        inventory.append(item)
        mapping.append({'tensor': name, 'status': status, 'aliases': sorted(aliases.get(name, {name})),
                        'entropy_evidence': related, 'minmax_direct_evidence': evidence['minmax'].get(name, [])})
    datasets = {}
    for split, count in [('calibration', 285), ('development', 46)]:
        path = ROOT / 'datasets' / (split + '_set') / 'tensor_manifest.json'
        rows = json.loads(path.read_text())
        if len(rows) != count:
            raise ValueError('Split count mismatch')
        sources.append(path)
        old_marker = ROOT / 'validation/h3-range' / (split + '-complete.json')
        capture = json.loads(old_marker.read_text())
        old_lock = ROOT / 'validation/h3-range/input-lock.json'
        if capture['input_lock_sha256'] != digest(old_lock):
            raise ValueError('Reference capture identity mismatch')
        sources.extend([old_marker, old_lock])
        for row in rows:
            tensor = ROOT / row['path']
            final = ROOT / 'validation/h3-range' / split / (row['sample_id'] + '-final.npz')
            if digest(tensor) != row['sha256'] or digest(final) != capture['files'][str(final)]:
                raise ValueError('Input or final reference changed')
            sources.extend([tensor, final])
        datasets[split] = rows
    write_json(OUT / 'tensor_inventory.json', inventory)
    write_json(OUT / 'tensor_mapping.json', mapping)
    sources.extend([OUT / 'tensor_inventory.json', OUT / 'tensor_mapping.json'])
    targets = [row for row in inventory if row['audit']]
    # 按图顺序采集，图表按模块分组而非假定所有分支串行。
    targets.sort(key=lambda row: producers.get(row['tensor'], (-1,))[0])
    sources.append(ROOT / 'benchmarks/h3-scale-study.json')
    write_json(OUT / 'manifest.json', {'sources': {str(p): digest(p) for p in sources}, 'targets': targets, 'datasets': datasets,
               'coverage': {'onnx_values': len(values), 'inspector_unique_names': len(evidence['entropy']),
                            'cache_entries': len(caches['entropy']), 'auditable_boundaries': len(targets),
                            'status_counts': {state: sum(row['status'] == state for row in inventory) for state in ['confirmed_int8', 'non_int8', 'unresolved']}},
               'method': 'Exact-name or proven same-shape one-input-one-output Reformat identity; fused internals remain unresolved',
               'validation_used': False})
    print(json.dumps(json.loads((OUT / 'manifest.json').read_text())['coverage'], indent=2))


if __name__ == '__main__':
    main()
