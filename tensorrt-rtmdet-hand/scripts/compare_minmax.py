# 对照 Entropy/MinMax 的真实末端输出与 cache 范围，保留 ORT 前景 anchor 索引。
import json
import os
from pathlib import Path
import numpy as np
os.environ.setdefault('MPLCONFIGDIR', '/tmp/rtmdet-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from detector_reference import ROOT, digest, write_json
from validate_int8 import load_raw, verify_hashes
from branch_metrics import score_statistics, bbox_statistics, magnitude
from range_metrics import decode_scale

OUT = ROOT / 'validation/h3-minmax'


def cache_ranges(path):
    lines = path.read_text().splitlines()
    result = {}
    for line in lines[1:]:
        name, encoded = line.rsplit(': ', 1)
        result[name] = 127 * decode_scale(encoded)
    return lines[0], result


def main():
    reports = {}
    for name, folder in [('entropy', 'h3-int8'), ('minmax', 'h3-minmax')]:
        base = ROOT / 'validation' / folder
        complete = json.loads((base / 'complete.json').read_text())
        verify_hashes(base, complete['outputs_sha256'])
        reports[name] = json.loads((ROOT / 'benchmarks' / (folder + '.json')).read_text())
        if reports[name]['complete_sha256'] != digest(base / 'complete.json'):
            raise ValueError('Report identity mismatch')
    metadata = reports['minmax']['cache']
    if metadata['calibration_algorithm'] != 'IInt8MinMaxCalibrator':
        raise ValueError('Wrong calibrator')
    old_config = reports['entropy']['config'].copy()
    new_config = reports['minmax']['config'].copy()
    old_config.pop('calibration_algorithm')
    new_config.pop('calibration_algorithm')
    if old_config != new_config:
        raise ValueError('Confounded build configurations')
    old_audit = json.loads((ROOT / 'validation/h3-int8/audit.json').read_text())
    new_audit = json.loads((OUT / 'audit.json').read_text())
    if old_audit['samples'] != new_audit['samples']:
        raise ValueError('Calibration order changed')
    arrays = {name: [[], []] for name in ['ort', 'entropy', 'minmax']}
    cases = json.loads((ROOT / 'validation/h0/cases.json').read_text())['samples']
    for case in cases:
        name = case['id']
        reference = np.load(ROOT / 'validation/h0' / (name + '.npz'))
        current = {'ort': (reference['boxes'].reshape(-1, 4), reference['scores'].reshape(-1)),
                   'entropy': load_raw(ROOT / 'validation/h3-int8/tensor', name),
                   'minmax': load_raw(OUT / 'tensor', name)}
        for mode in arrays:
            for index in range(2):
                arrays[mode][index].append(current[mode][index])
    arrays = {mode: [np.concatenate(parts) for parts in pair] for mode, pair in arrays.items()}
    foreground = arrays['ort'][1] > np.float32(.3)
    stats = {}
    for mode, (boxes, scores) in arrays.items():
        stats[mode] = {'all_scores': score_statistics(scores),
                       'ort_foreground_scores': magnitude(scores[foreground]),
                       'ort_foreground_boxes': bbox_statistics(arrays['ort'][0][foreground], boxes[foreground], 1.)}
    ranges = {}
    headers = {}
    for mode, folder in [('entropy', 'h3-int8'), ('minmax', 'h3-minmax')]:
        headers[mode], ranges[mode] = cache_ranges(ROOT / 'validation' / folder / 'rtmdet_hand_int8.cache')
    tensors = ['input', '702', '706', '710', '714', '718', '744', '748', '752']
    range_rows = [{'tensor': name, 'entropy_R': ranges['entropy'].get(name), 'minmax_R': ranges['minmax'].get(name)} for name in tensors]
    for mode, engine in [('entropy', 'rtmdet_hand_int8_fp16.engine'), ('minmax', 'rtmdet_hand_int8_minmax_fp16.engine')]:
        layers = json.loads((ROOT / 'engines' / (engine + '.layers.json')).read_text())['Layers']
        for row in range_rows:
            row[mode + '_visible_boundaries'] = [
                {'layer': layer['Name'], 'mode': direction, 'format': tensor.get('Format/Datatype', '')}
                for layer in layers
                for direction in ['Inputs', 'Outputs']
                for tensor in layer.get(direction, [])
                if tensor.get('Name') == row['tensor']
            ]
    summary = {'branches': stats, 'ranges': range_rows, 'cache_headers': headers,
               'report_sha256': {mode: digest(ROOT / 'benchmarks' / (folder + '.json')) for mode, folder in [('entropy', 'h3-int8'), ('minmax', 'h3-minmax')]},
               'same_calibration_order': True, 'only_algorithm_config_differs': True,
               'script_sha256': digest(Path(__file__))}
    write_json(OUT / 'comparison.json', summary)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for mode, (_, scores) in arrays.items():
        axes[0].hist(scores, bins=np.linspace(0, 1, 101), histtype='step', log=True, label=mode)
        axes[1].plot(np.sort(scores[foreground]), label=mode)
    x = np.arange(len(tensors))
    for offset, mode in [(-.2, 'entropy'), (.2, 'minmax')]:
        axes[2].bar(x + offset, [ranges[mode].get(name, np.nan) for name in tensors], width=.4, label=mode)
    axes[0].set_title('All development scores')
    axes[0].set_xlabel('Score')
    axes[1].set_title('575 fixed ORT foreground anchors (sorted separately)')
    axes[1].set_xlabel('Rank within each distribution')
    axes[2].set_title('Calibration cache R = 127 * scale')
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(tensors, rotation=45)
    for ax in axes:
        ax.legend()
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(OUT / 'review/comparison.png', dpi=140)
    plt.close(fig)
    page = OUT / 'review/index.html'
    content = page.read_text()
    marker = '<!-- algorithm-comparison -->'
    content = content.split(marker)[0]
    rows = []
    for mode in ['entropy', 'minmax']:
        detection = reports[mode]['summary_vs']['ort']
        rows.append(f'<tr><td>{mode}</td><td>{detection["actual_boxes"]}</td><td>{55 - detection["missing"]}</td><td>{detection["missing"]}</td><td>{detection["extra"]}</td><td>{stats[mode]["ort_foreground_scores"]["mean"]:.6f}</td></tr>')
    section = '<section><h2>Entropy / MinMax 对照</h2><p>两个版本均未通过原数值门槛。下表匹配参考为 ORT，不是真实 GT。</p><table><tr><th>算法</th><th>检测框</th><th>匹配</th><th>缺失</th><th>额外</th><th>固定前景平均 Score</th></tr>' + ''.join(rows) + '</table><img src="comparison.png"></section>'
    page.write_text(content + marker + section)
    write_json(OUT / 'review/manifest.json', {
        'report_sha256': digest(ROOT / 'benchmarks/h3-minmax.json'),
        'comparison_sha256': digest(OUT / 'comparison.json'),
        'outputs_sha256': {path.name: digest(path) for path in (OUT / 'review').iterdir() if path.is_file() and path.name != 'manifest.json'},
    })
    print(json.dumps({'ranges': range_rows, 'branches': {k: {'max_score': v['all_scores']['maximum'], 'foreground_mean': v['ort_foreground_scores']['mean'], 'bbox_center_mean': v['ort_foreground_boxes']['center_input_px']['mean']} for k, v in stats.items()}}, indent=2))


if __name__ == '__main__':
    main()
