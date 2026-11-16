# 核验历史预处理与原ONNX，派生预NMS图并保存开发集参考及校准输入。
import inspect
import json
from types import SimpleNamespace
from pathlib import Path
import cv2
import numpy as np
import onnx
import onnxruntime as ort
from rtmlib.tools.object_detection.rtmdet import RTMDet
from detector_reference import ROOT, MEAN, STD, digest, write_json, preprocess, postprocess


def main():
    output = ROOT / 'validation/h0'
    if output.exists():
        raise ValueError('H0输出已存在，拒绝覆盖')
    output.mkdir(parents=True)
    source = ROOT / 'models/rtmdet_hand.onnx'
    assert digest(source) == '568d3ea97a5b142488366b67e036b6a5cb0a1fef9087a710cb8e66b6979fbac2'
    model = onnx.load(str(source))
    constants = {t.name: onnx.numpy_helper.to_array(t) for t in model.graph.initializer}
    for key, expected in [('1443', 200), ('1444', 0.6), ('1445', 0.05), ('1506', 100), ('1458', 2100)]:
        assert np.allclose(constants[key], expected)
    derived = ROOT / 'models/rtmdet_hand_pre_nms.onnx'
    onnx.utils.extract_model(str(source), str(derived), ['input'], ['1442', '1415'])
    child = onnx.load(str(derived))
    original_nodes = {n.name: n.SerializeToString() for n in model.graph.node}
    assert all(original_nodes[n.name] == n.SerializeToString() for n in child.graph.node)
    original_weights = {t.name: t.SerializeToString() for t in model.graph.initializer}
    assert all(original_weights[t.name] == t.SerializeToString() for t in child.graph.initializer)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    sessions = [ort.InferenceSession(str(p), sess_options=options, providers=['CPUExecutionProvider']) for p in [source, derived]]
    assert sessions[1].get_outputs()[0].shape == [1, 2100, 4]
    assert sessions[1].get_outputs()[1].shape == [1, 2100, 1]
    contract = {
        'status': 'verified_historical_ort_contract', 'official_training_contract_verified': False,
        'source_sha256': digest(source), 'derived_sha256': digest(derived),
        'input': {'name': 'input', 'shape': [1, 3, 320, 320], 'dtype': 'float32'},
        'pre_nms_outputs': {'1442': [1, 2100, 4], '1415': [1, 2100, 1]},
        'preprocessing': {'color': 'BGR', 'mean': MEAN.tolist(), 'std': STD.tolist(),
            'divide_255': False, 'resize': 'floor(width*r),floor(height*r); INTER_LINEAR',
            'padding': 'right/bottom,114 before normalization', 'ratio': 'min(320/H,320/W)'},
        'postprocessing': {'classes': 1, 'box_format': 'xyxy in resized pixels',
            'nms_score_threshold': 0.05, 'nms_iou_threshold': 0.6, 'max_output_per_class': 200,
            'keep_top_k': 100, 'pre_top_k': 2100, 'business_threshold': 0.3,
            'threshold_operator': '>', 'restore': 'xyxy/r, no clipping',
            'tie_policy': 'stable ascending anchor index; original ONNX tie ordering may differ'},
        'rtmlib_source_sha256': digest(inspect.getfile(RTMDet)),
        'implementation_sha256': digest(ROOT / 'scripts/detector_reference.py'),
        'workspace_bytes': 2147483648, 'tf32': False,
        'gates': {'fp32': {'missing': 0, 'extra': 0, 'min_iou': 0.999, 'max_score_delta': 0.0001},
                  'fp16': {'missing': 0, 'extra': 0, 'min_iou': 0.95, 'max_score_delta': 0.02, 'max_center_normalized': 0.01}}
    }
    config = SimpleNamespace(model_input_size=(320, 320), mean=tuple(MEAN), std=tuple(STD))
    counts = {}
    equivalence = []
    preprocess_error = 0.0
    cases = []
    for split in ['calibration', 'development']:
        rows = [json.loads(line) for line in (ROOT / f'datasets/{split}_set/manifest.jsonl').read_text().splitlines()]
        tensor_dir = ROOT / f'datasets/{split}_set/tensors'
        tensor_dir.mkdir(exist_ok=True)
        tensor_rows = []
        for row in rows:
            image_path = ROOT / row['path']
            assert digest(image_path) == row['sha256']
            image = cv2.imread(str(image_path))
            tensor, ratio = preprocess(image)
            legacy, legacy_ratio = RTMDet.preprocess(config, image)
            legacy = np.ascontiguousarray(legacy.transpose(2, 0, 1)[None], dtype=np.float32)
            error = float(np.abs(legacy - tensor).max())
            preprocess_error = max(preprocess_error, error)
            assert error == 0 and ratio == legacy_ratio
            tensor_path = tensor_dir / (row['sample_id'] + '.bin')
            tensor.tofile(tensor_path)
            tensor_rows.append({'sample_id': row['sample_id'], 'path': str(tensor_path.relative_to(ROOT)),
                                'sha256': digest(tensor_path), 'shape': list(tensor.shape), 'dtype': 'float32',
                                'source_sha256': row['sha256']})
            if split == 'development':
                original, labels = sessions[0].run(None, {'input': tensor})
                boxes, scores = sessions[1].run(None, {'input': tensor})
                assert np.isfinite(original).all() and np.all(labels == 0)
                expected = original[0, original[0, :, 4] > np.float32(0.3)].astype(np.float64)
                expected[:, :4] /= ratio
                actual = postprocess(boxes, scores, ratio)
                assert expected.shape == actual.shape, row['sample_id']
                difference = float(np.abs(expected - actual).max()) if len(actual) else 0.0
                assert difference < 1e-4, (row['sample_id'], difference)
                np.savez(output / (row['sample_id'] + '.npz'), boxes=boxes, scores=scores,
                         dets=original, labels=labels, decoded=actual)
                equivalence.append({'sample_id': row['sample_id'], 'detections': len(actual), 'max_abs': difference})
                cases.append({'id': row['sample_id'], 'image': str(image_path), 'tensor': str(tensor_path),
                              'ratio': ratio, 'width': image.shape[1], 'height': image.shape[0]})
        write_json(ROOT / f'datasets/{split}_set/tensor_manifest.json', tensor_rows)
        counts[split] = len(rows)
    write_json(ROOT / 'configs/rtmdet_hand_reference.json', contract)
    write_json(output / 'cases.json', {'samples': cases})
    write_json(ROOT / 'benchmarks/h0-reference.json', {'counts': counts, 'preprocess_max_abs': preprocess_error,
        'onnx_equivalence': equivalence, 'reference_sha256': digest(ROOT / 'configs/rtmdet_hand_reference.json'),
        'validation_used': False, 'onnxruntime_version': ort.__version__, 'opencv_version': cv2.__version__})
    write_json(output / 'complete.json', {
        'reference_sha256': digest(ROOT / 'configs/rtmdet_hand_reference.json'),
        'outputs_sha256': {p.name: digest(p) for p in output.iterdir() if p.is_file() and p.name != 'complete.json'}
    })
    print('H0 PASS', counts, 'detections', sum(r['detections'] for r in equivalence))


if __name__ == '__main__':
    main()
