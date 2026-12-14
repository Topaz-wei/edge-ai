# 核对真实ONNX拓扑，导出独立Activation模型及冻结诊断输入；不改动正式资产。
import copy
import json
from pathlib import Path
import onnx
from detector_reference import ROOT, digest, write_json
from analyze_int8_branches import verify_sources

OUT = ROOT / 'validation/h3-activation'
POINTS = [
    ('752', 'backbone_stage1', 'Mul_41', [1,32,80,80]),
    ('811', 'backbone_stage2', 'Mul_87', [1,64,40,40]),
    ('870', 'backbone_stage3', 'Mul_133', [1,128,20,20]),
    ('923', 'backbone_stage4', 'Mul_175', [1,256,10,10]),
    ('1085', 'shared_head_s8', 'Mul_294', [1,64,40,40]),
    ('1093', 'shared_head_s16', 'Mul_300', [1,64,20,20]),
    ('1101', 'shared_head_s32', 'Mul_306', [1,64,10,10]),
    ('1118', 'cls_logits_s8', 'Conv_319', [1,1,40,40]),
    ('1154', 'cls_logits_s16', 'Conv_347', [1,1,20,20]),
    ('1190', 'cls_logits_s32', 'Conv_375', [1,1,10,10]),
    ('1135', 'reg_raw_s8', 'Conv_332', [1,4,40,40]),
    ('1171', 'reg_raw_s16', 'Conv_360', [1,4,20,20]),
    ('1207', 'reg_raw_s32', 'Conv_388', [1,4,10,10]),
]


def prepare():
    verify_sources()
    if OUT.exists():
        raise ValueError('Diagnostic directory already exists')
    source = ROOT / 'models/rtmdet_hand_pre_nms.onnx'
    contract = json.loads((ROOT / 'configs/rtmdet_hand_reference.json').read_text())
    if digest(source) != contract['derived_sha256']:
        raise ValueError('Source ONNX mismatch')
    model = onnx.shape_inference.infer_shapes(onnx.load(str(source)))
    values = {v.name: v for v in list(model.graph.value_info) + list(model.graph.output)}
    producers = {out: node for node in model.graph.node for out in node.output}
    consumers = {name: [n.name for n in model.graph.node if name in n.input] for name, *_ in POINTS}
    expected_consumers = {'1085': ['Conv_307','Conv_320'], '1093': ['Conv_335','Conv_348'], '1101': ['Conv_363','Conv_376']}
    outputs = [{'name': '1442', 'file': 'boxes', 'shape': [1,2100,4]},
               {'name': '1415', 'file': 'scores', 'shape': [1,2100,1]}]
    for name, label, producer, shape in POINTS:
        value = values[name]
        actual = [d.dim_value for d in value.type.tensor_type.shape.dim]
        if actual != shape or producers[name].name != producer or value.type.tensor_type.elem_type != onnx.TensorProto.FLOAT:
            raise ValueError('Probe topology/shape mismatch: ' + name)
        if name in expected_consumers and sorted(consumers[name]) != sorted(expected_consumers[name]):
            raise ValueError('Shared branch entry mismatch')
        model.graph.output.append(copy.deepcopy(value))
        outputs.append({'name': name, 'file': label, 'shape': shape, 'producer': producer, 'consumers': consumers[name]})
    onnx.checker.check_model(model)
    OUT.mkdir()
    onnx.save(model, str(OUT / 'probe.onnx'))
    cases = json.loads((ROOT / 'validation/h0/cases.json').read_text())['samples']
    selected = json.loads((ROOT / 'benchmarks/h3-branch-analysis.json').read_text())['selected_development']
    audit = json.loads((ROOT / 'validation/h3-int8/audit.json').read_text())
    audit['onnx_path'] = str(OUT / 'probe.onnx')
    audit['onnx_sha256'] = digest(OUT / 'probe.onnx')
    write_json(OUT / 'audit.json', audit)
    for label, subset in [('pilot', [s for s in cases if s['id'] in selected]), ('full', cases)]:
        write_json(OUT / (label + '.json'), {'onnx': str(OUT / 'probe.onnx'), 'outputs': outputs,
                   'samples': subset, 'audit': str(OUT / 'audit.json')})
    files = [source, ROOT / 'configs/rtmdet_hand_reference.json', OUT / 'probe.onnx', OUT / 'audit.json',
             OUT / 'pilot.json', OUT / 'full.json', ROOT / 'validation/h3-int8/audit.json']
    files += [Path(s['tensor']) for s in cases] + [Path(s['path']) for s in audit['samples']]
    files += list((ROOT / 'engines').glob('*.engine'))
    files += list((ROOT / 'validation/h3-int8').glob('*.cache'))
    write_json(OUT / 'input-lock.json', {str(p): digest(p) for p in files})
    print('Prepared 13 probes + 2 final outputs; pilot', len(selected), 'full', len(cases))


if __name__ == '__main__':
    prepare()
