# 分组采集 ORT 全网络边界，以直方图筛选、完整元素精确 MSE 选择范围，保持 Engine 不变。
import copy
import json
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
from detector_reference import ROOT, digest, write_json
from network_range_inventory import OUT, MODEL
from network_range_metrics import profile, histogram_metrics
from scale_study_metrics import evaluate, choose_channels


def verify_sources(manifest):
    for filename, expected in manifest['sources'].items():
        if digest(Path(filename)) != expected:
            raise ValueError('Audit source changed: ' + filename)


def capture(group, manifest, index):
    folder = OUT / 'raw'
    folder.mkdir(exist_ok=True)
    model = onnx.shape_inference.infer_shapes(onnx.load(str(MODEL)))
    values = {v.name: v for v in list(model.graph.value_info) + list(model.graph.input)}
    for item in group:
        if item['tensor'] != 'input':
            model.graph.output.append(copy.deepcopy(values[item['tensor']]))
    onnx.checker.check_model(model)
    graph_path = OUT / 'graphs' / f'group_{index:02d}.onnx'
    graph_path.parent.mkdir(exist_ok=True)
    onnx.save(model, str(graph_path))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(graph_path), sess_options=options, providers=['CPUExecutionProvider'])
    names = ['1442', '1415'] + [item['tensor'] for item in group if item['tensor'] != 'input']
    output_hashes = {}
    for split, rows in manifest['datasets'].items():
        maps = {item['tensor']: np.lib.format.open_memmap(str(folder / f'{split}_{item["tensor"]}.npy'), mode='w+', dtype=np.float32,
                shape=(len(rows),) + tuple(item['shape'][1:])) for item in group}
        for i, row in enumerate(rows):
            image = np.fromfile(ROOT / row['path'], dtype=np.float32).reshape(1, 3, 320, 320)
            outputs = session.run(names, {'input': image})
            reference = np.load(ROOT / 'validation/h3-range' / split / (row['sample_id'] + '-final.npz'))
            if not np.array_equal(outputs[0], reference['boxes']) or not np.array_equal(outputs[1], reference['scores']):
                raise ValueError(f'ORT final output perturbation: group {index}, {row["sample_id"]}')
            obtained = dict(zip(names, outputs))
            obtained['input'] = image
            for name, target in maps.items():
                target[i] = obtained[name][0]
        for name, array in maps.items():
            array.flush()
            path = folder / f'{split}_{name}.npy'
            output_hashes[str(path)] = digest(path)
        del maps
        print(f'group {index}: {split} capture complete; final outputs exact', flush=True)
    write_json(OUT / 'graphs' / f'group_{index:02d}-capture.json', {'graph_sha256': digest(graph_path), 'files': output_hashes,
               'final_outputs_equal_reference': True, 'calibration': 285, 'development': 46})


def study(item, known):
    name = item['tensor']
    calibration = np.load(OUT / 'raw' / f'calibration_{name}.npy', mmap_mode='r')
    development = np.load(OUT / 'raw' / f'development_{name}.npy', mmap_mode='r')
    stats, histograms = {}, {}
    for split, data in [('calibration', calibration), ('development', development)]:
        stats[split], histograms[split] = profile(data, item['entropy_scale'])
    cal = stats['calibration']
    maximum = max(cal['absmax'], 1e-12)
    entropy = item['entropy_scale'] * 127
    candidates = [('entropy', entropy), ('absmax', maximum)]
    if item['minmax_scale'] is not None:
        candidates.append(('minmax_cache', item['minmax_scale'] * 127))
    candidates.extend(('percentile_' + p, max(r, 1e-12)) for p, r in cal['abs_percentiles_approx'].items())
    low = max(min(entropy, cal['abs_percentiles_approx']['99']) * .5, 1e-12)
    candidates.extend((f'grid_{i:02d}', float(r)) for i, r in enumerate(np.geomspace(low, maximum, 32)))
    if name in known:
        candidates.append(('previous_exact_best', known[name]))
    approximate = [{'name': label, 'R': radius, 'calibration': histogram_metrics(histograms['calibration'], radius)} for label, radius in candidates]
    chosen = {r['name'] for r in sorted(approximate, key=lambda r: r['calibration']['squared_error'])[:5]}
    chosen.update(['entropy', 'absmax', 'minmax_cache', 'previous_exact_best'])
    exact = []
    for candidate in approximate:
        if candidate['name'] in chosen:
            ranges = np.full(calibration.shape[1], candidate['R'])
            exact.append({'name': candidate['name'], 'R': candidate['R'], 'calibration': evaluate(calibration, ranges)})
    best = min(exact, key=lambda r: r['calibration']['squared_error'])
    # 选择完成以后才计算固定候选的 development 指标，绝不回流到 argmin。
    for candidate in exact:
        candidate['development'] = evaluate(development, np.full(development.shape[1], candidate['R']))
    for candidate in approximate:
        candidate['development'] = histogram_metrics(histograms['development'], candidate['R'])
    result = {'tensor': name, 'module': item['module'], 'statistics': stats, 'approximate_candidates': approximate,
              'exact_candidates': exact, 'best': best, 'selection': 'calibration exact SSE minimum among histogram top5 + fixed controls',
              'histogram_bins': 65536, 'raw_sha256': {split: digest(OUT / 'raw' / f'{split}_{name}.npy') for split in ['calibration', 'development']}}
    write_json(OUT / 'sweep' / f'{name}.json', result)
    print(f'{name}: Entropy {exact[0]["calibration"]["relative_l2"]} -> selected {best["calibration"]["relative_l2"]}', flush=True)
    return result


def oracle(result):
    name = result['tensor']
    cal = np.load(OUT / 'raw' / f'calibration_{name}.npy', mmap_mode='r')
    dev = np.load(OUT / 'raw' / f'development_{name}.npy', mmap_mode='r')
    absolute = np.abs(cal)
    maxima = absolute.max(axis=(0, 2, 3)).astype(np.float64)
    percentiles = np.percentile(absolute, [99, 99.9, 99.99, 99.999], axis=(0, 2, 3))
    del absolute
    candidates = [np.full(cal.shape[1], result['best']['R']), maxima] + list(percentiles)
    candidates.extend(maxima * fraction for fraction in np.geomspace(.1, 1., 32))
    # calibration全零通道使用可表达开发值的极小正scale，避免零range歧义。
    candidates = [np.maximum(r, 1e-12) for r in candidates]
    metrics = [evaluate(cal, r) for r in candidates]
    selected = choose_channels(candidates, metrics)
    return {'tensor': name, 'ranges': selected.tolist(), 'calibration': evaluate(cal, selected), 'development': evaluate(dev, selected),
            'selection': 'top5 tensors by calibration residual; channelwise calibration SSE minimum',
            'candidate_ranges': [r.tolist() for r in candidates], 'candidate_calibration': metrics}


def main():
    manifest_path = OUT / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    verify_sources(manifest)
    scripts = [Path(__file__), Path(__file__).with_name('network_range_metrics.py'), Path(__file__).with_name('scale_study_metrics.py')]
    identity = {'manifest_sha256': digest(manifest_path), 'scripts': {str(p.resolve()): digest(p) for p in scripts}}
    lock = OUT / 'runner-lock.json'
    if lock.exists() and json.loads(lock.read_text()) != identity:
        raise ValueError('Runner identity changed')
    write_json(lock, identity)
    (OUT / 'sweep').mkdir(exist_ok=True)
    previous = json.loads((ROOT / 'benchmarks/h3-scale-study.json').read_text())
    known = {t['tensor']: t['best']['ranges'][0] for t in previous['tensors']}
    results = []
    targets = manifest['targets']
    for group_index, start in enumerate(range(0, len(targets), 8)):
        group = targets[start:start + 8]
        if not all((OUT / 'sweep' / (item['tensor'] + '.json')).exists() for item in group):
            capture(group, manifest, group_index)
        for item in group:
            path = OUT / 'sweep' / (item['tensor'] + '.json')
            results.append(json.loads(path.read_text()) if path.exists() else study(item, known))
        keep = {row['tensor'] for row in sorted(results, key=lambda row: row['best']['calibration']['relative_l2'] or 0., reverse=True)[:5]}
        # 只删除本实验创建的临时数组，最多保留五个残余最大的边界用于后续oracle。
        for row in results:
            if row['tensor'] not in keep:
                for split in ['calibration', 'development']:
                    path = OUT / 'raw' / f'{split}_{row["tensor"]}.npy'
                    if path.exists():
                        path.unlink()
        write_json(OUT / 'progress.json', {'completed': len(results), 'total': len(targets), 'oracle_pool': sorted(keep)})
    focused = sorted(results, key=lambda row: row['best']['calibration']['relative_l2'] or 0., reverse=True)[:5]
    oracles = []
    for result in focused:
        path = OUT / 'sweep' / ('oracle_' + result['tensor'] + '.json')
        value = json.loads(path.read_text()) if path.exists() else oracle(result)
        write_json(path, value)
        oracles.append(value)
        print('oracle complete: ' + result['tensor'], flush=True)
    write_json(OUT / 'sweep/oracle_results.json', oracles)
    write_json(OUT / 'sweep/per_tensor_results.json', results)
    selected = {'source_manifest_sha256': digest(manifest_path), 'runner_lock_sha256': digest(lock),
                'selection': 'calibration-only exact SSE among finite screened candidates', 'applied_to_engine': False,
                'ranges': {row['tensor']: {'R': row['best']['R'], 'scale': row['best']['R']/127, 'symmetric_dynamic_range': [-row['best']['R'], row['best']['R']],
                                         'candidate': row['best']['name'], 'calibration_relative_l2': row['best']['calibration']['relative_l2'],
                                         'development_relative_l2': row['best']['development']['relative_l2']} for row in results}}
    write_json(OUT / 'sweep/selected_ranges.json', selected)
    for split in ['calibration', 'development']:
        write_json(OUT / 'statistics' / (split + '_stats.json'), {row['tensor']: row['statistics'][split] for row in results})
    verify_sources(manifest)
    write_json(OUT / 'complete.json', {'manifest_sha256': digest(manifest_path), 'runner_lock_sha256': digest(lock),
               'tensor_count': len(results), 'oracle_count': len(oracles), 'final_outputs_exact': True,
               'selected_ranges_sha256': digest(OUT / 'sweep/selected_ranges.json'),
               'results_sha256': digest(OUT / 'sweep/per_tensor_results.json'), 'oracles_sha256': digest(OUT / 'sweep/oracle_results.json')})
    print('C2 computation complete', flush=True)


if __name__ == '__main__':
    main()
