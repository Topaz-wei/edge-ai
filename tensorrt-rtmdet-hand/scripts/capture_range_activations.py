# 用独立ORT图采集全量参考激活到磁盘，分别保留校准/开发集合，不执行TensorRT构建。
import copy
import json
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
from detector_reference import ROOT, digest, write_json
from analyze_int8_branches import verify_sources

OUT = ROOT/'validation/h3-range'
POINTS = ['input','1521','702','706','710','714','718','726','734','743','744','747','748','752','811','870','923','1085','1093','1101']


def verify_lock():
    for p,h in json.loads((OUT/'input-lock.json').read_text()).items():
        if digest(Path(p)) != h:
            raise ValueError('Changed input: '+p)


def prepare():
    verify_sources()
    if OUT.exists():
        raise ValueError('Range directory exists')
    source = ROOT/'models/rtmdet_hand_pre_nms.onnx'
    model = onnx.shape_inference.infer_shapes(onnx.load(str(source)))
    shapes = {v.name:v for v in list(model.graph.value_info)+list(model.graph.input)}
    outputs = []
    for name in POINTS:
        value = shapes[name]
        shape = [d.dim_value for d in value.type.tensor_type.shape.dim]
        outputs.append({'name':name,'shape':shape})
        if name != 'input':
            model.graph.output.append(copy.deepcopy(value))
    onnx.checker.check_model(model)
    OUT.mkdir()
    onnx.save(model,str(OUT/'reference-probe.onnx'))
    datasets = {}
    files = [source,OUT/'reference-probe.onnx',Path(__file__).resolve(),ROOT/'scripts/detector_reference.py',
             ROOT/'configs/rtmdet_hand_reference.json',ROOT/'validation/h3-int8/rtmdet_hand_int8.cache',
             ROOT/'engines/rtmdet_hand_int8_fp16.engine.layers.json',ROOT/'engines/rtmdet_hand_int8_fp16.engine']
    for split,count in [('calibration',285),('development',46)]:
        manifest = ROOT/'datasets'/(split+'_set')/'tensor_manifest.json'
        rows = json.loads(manifest.read_text())
        if len(rows) != count:
            raise ValueError('Unexpected sample count')
        for row in rows:
            p=ROOT/row['path']
            if digest(p) != row['sha256']:
                raise ValueError('Tensor changed')
            files.append(p)
        files.append(manifest)
        datasets[split]=rows
    write_json(OUT/'config.json',{'outputs':outputs,'datasets':datasets})
    files.append(OUT/'config.json')
    write_json(OUT/'input-lock.json',{str(p):digest(p) for p in files})


def capture(split):
    verify_lock()
    marker=OUT/(split+'-complete.json')
    if marker.exists():
        record=json.loads(marker.read_text())
        for p,h in record['files'].items():
            if digest(Path(p)) != h:
                raise ValueError('Capture changed')
        return
    config=json.loads((OUT/'config.json').read_text())
    rows=config['datasets'][split]
    folder=OUT/split
    folder.mkdir(exist_ok=False)
    maps={o['name']:np.lib.format.open_memmap(str(folder/(o['name']+'.npy')),mode='w+',dtype=np.float32,
          shape=(len(rows),)+tuple(o['shape'][1:])) for o in config['outputs']}
    options=ort.SessionOptions()
    options.intra_op_num_threads=2
    session=ort.InferenceSession(str(OUT/'reference-probe.onnx'),sess_options=options,providers=['CPUExecutionProvider'])
    names=['1442','1415']+POINTS[1:]
    final_files=[]
    for i,row in enumerate(rows):
        value=np.fromfile(ROOT/row['path'],dtype=np.float32).reshape(1,3,320,320)
        actual=session.run(names,{'input':value})
        maps['input'][i]=value[0]
        for name,arr in zip(names,actual):
            if not np.isfinite(arr).all():
                raise ValueError('Nonfinite activation')
            if name in maps:
                maps[name][i]=arr[0]
        if split=='development':
            gold=np.load(ROOT/'validation/h0'/(row['sample_id']+'.npz'))
            if not np.array_equal(actual[0],gold['boxes']) or not np.array_equal(actual[1],gold['scores']):
                raise ValueError('ORT probe final output changed')
        np.savez(folder/(row['sample_id']+'-final.npz'),boxes=actual[0],scores=actual[1])
        if (i+1)%25==0:
            print(split,i+1,'/',len(rows),flush=True)
    for a in maps.values():
        a.flush()
    del maps
    verify_lock()
    write_json(marker,{'count':len(rows),'input_lock_sha256':digest(OUT/'input-lock.json'),
                      'files':{str(p):digest(p) for p in folder.glob('*') if p.is_file()},
                      'development_final_equal_original':split=='development'})
    print(split,'complete',flush=True)


if __name__=='__main__':
    import sys
    if sys.argv[1]=='prepare':
        prepare()
    else:
        for split in ['calibration','development']:
            capture(split)
