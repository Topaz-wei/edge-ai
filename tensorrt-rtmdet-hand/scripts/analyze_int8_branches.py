# 分别分析RTMDet Score与Bbox输出：固定anchor对齐、ORT定义前景，诊断阈值不修改正式配置。
import csv
import json
import os
from pathlib import Path
import cv2
import numpy as np
os.environ.setdefault('MPLCONFIGDIR', '/tmp/rtmdet-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from detector_reference import ROOT, digest, write_json, postprocess
from validate_int8 import load_raw, verify_hashes
from validate_stages import match
from branch_metrics import THRESHOLDS, score_statistics, bbox_statistics, magnitude

OUT = ROOT / 'validation/h3-branch-analysis'
MODES = ['ort', 'fp32', 'fp16', 'int8']
COLORS = {'ort': '#1671c5', 'fp32': '#20974c', 'fp16': '#e78313', 'int8': '#be3bac'}


def verify_sources():
    identities = {}
    for directory, name in [('h0', 'complete.json'), ('h1-h2', 'fp32-complete.json'),
                            ('h1-h2', 'fp16-complete.json'), ('h3-int8', 'complete.json')]:
        folder = ROOT / 'validation' / directory
        complete_path = folder / name
        record = json.loads(complete_path.read_text())
        verify_hashes(folder, record['outputs_sha256'])
        identities[str(complete_path)] = digest(complete_path)
    h3 = ROOT / 'validation/h3-int8'
    for path, sha in json.loads((h3 / 'input-lock.json').read_text()).items():
        assert digest(Path(path)) == sha, path
    meta = json.loads((h3 / 'rtmdet_hand_int8.cache.meta.json').read_text())
    assert meta['engine_sha256'] == digest(ROOT / 'engines/rtmdet_hand_int8_fp16.engine')
    for mode in ['fp32', 'fp16']:
        c = json.loads((ROOT / 'validation/h1-h2' / (mode + '-complete.json')).read_text())
        assert c['engine_sha256'] == digest(ROOT / f'engines/rtmdet_hand_{mode}.engine')
    cal = json.loads((OUT / 'calibration-complete.json').read_text())
    verify_hashes(OUT, cal['files_sha256'])
    assert cal['engine_sha256'] == meta['engine_sha256']
    assert cal['input_lock_sha256'] == digest(OUT / 'input-lock.json')
    for path, sha in json.loads((OUT / 'input-lock.json').read_text()).items():
        assert digest(Path(path)) == sha, path
    identities[str(OUT / 'calibration-complete.json')] = digest(OUT / 'calibration-complete.json')
    identities[str(Path(__file__).resolve())] = digest(Path(__file__).resolve())
    identities[str(ROOT / 'scripts/branch_metrics.py')] = digest(ROOT / 'scripts/branch_metrics.py')
    return identities


def analyze_sample(case, arrays):
    reference_boxes, reference_scores = arrays['ort']
    foreground = reference_scores > np.float32(.3)
    result = {'sample_id': case['id'], 'image': case['image'], 'ratio': case['ratio'],
              'foreground_definition': 'ORT score > float32(0.3), same anchor indices',
              'score': {}, 'bbox_vs_ort': {}, 'diagnostic_nms_counts': {}, 'hybrid_diagnostic': {}}
    for mode, (boxes, scores) in arrays.items():
        result['score'][mode] = score_statistics(scores)
        result['diagnostic_nms_counts'][mode] = {str(t): len(postprocess(boxes, scores, case['ratio'], t)) for t in THRESHOLDS}
        if mode != 'ort':
            result['bbox_vs_ort'][mode] = {
                'all_anchors': bbox_statistics(reference_boxes, boxes, case['ratio']),
                'ort_foreground_anchors': bbox_statistics(reference_boxes[foreground], boxes[foreground], case['ratio'])
            }
    # 交换末端输出只作反事实诊断，不对应任何真实engine或正式验收。
    if 'int8' in arrays:
        ort_final = postprocess(reference_boxes, reference_scores, case['ratio'])
        for name, boxes, scores in [
            ('ort_boxes_int8_scores', reference_boxes, arrays['int8'][1]),
            ('int8_boxes_ort_scores', arrays['int8'][0], reference_scores)
        ]:
            hybrid = postprocess(boxes, scores, case['ratio'])
            result['hybrid_diagnostic'][name] = match(ort_final, hybrid, max(case['width'], case['height']))
    return result


def representatives(records):
    selected = []
    reasons = {}
    def add(row, reason):
        if row['sample_id'] not in selected:
            selected.append(row['sample_id'])
            reasons[row['sample_id']] = []
        reasons[row['sample_id']].append(reason)
    empty = [r for r in records if r['diagnostic_nms_counts']['ort']['0.3'] == 0]
    if empty:
        add(empty[0], 'ORT零业务框')
    positives = [r for r in records if r['diagnostic_nms_counts']['ort']['0.3'] > 0]
    add(max(positives, key=lambda r: r['score']['ort']['maximum']), 'ORT最高置信度')
    add(min(positives, key=lambda r: r['score']['ort']['maximum']), 'ORT最低非零检测置信度')
    add(max(positives, key=lambda r: r['diagnostic_nms_counts']['ort']['0.3']), 'ORT最多业务框')
    ordered = sorted(positives, key=lambda r: r['bbox_vs_ort']['int8']['ort_foreground_anchors']['center_input_px']['mean'])
    for index, reason in [(0, 'ORT前景anchor中心误差最小'), (len(ordered)//2, 'ORT前景anchor中心误差中位'), (-1, 'ORT前景anchor中心误差最大')]:
        add(ordered[index], reason)
    add(next(r for r in records if r['sample_id'] == 'DEV0018'), '历史小框与重叠框案例')
    return selected, reasons


def save_raw_and_tables(name, arrays):
    folder = OUT / 'raw-selected' / name
    folder.mkdir(parents=True, exist_ok=True)
    reference = arrays['ort'][0].astype(np.float64)
    order = np.argsort(-arrays['ort'][1], kind='stable')[:20]
    rows = []
    top = []
    for mode, (boxes, scores) in arrays.items():
        np.savez(folder / (mode + '.npz'), **{'1442': boxes.reshape(1, 2100, 4), '1415': scores.reshape(1, 2100, 1)})
        delta = boxes.astype(np.float64) - reference
        centers = np.linalg.norm((delta[:, :2] + delta[:, 2:]) / 2, axis=1)
        for anchor in range(2100):
            rows.append({'precision': mode, 'anchor': anchor, 'ort_foreground': int(arrays['ort'][1][anchor] > np.float32(.3)),
                         'score': float(scores[anchor]), 'ort_score': float(arrays['ort'][1][anchor]),
                         **{axis: float(boxes[anchor, i]) for i, axis in enumerate(['x1', 'y1', 'x2', 'y2'])},
                         **{'delta_' + axis: float(delta[anchor, i]) for i, axis in enumerate(['x1', 'y1', 'x2', 'y2'])},
                         'center_error_input_px': float(centers[anchor]),
                         'width_delta_input_px': float(delta[anchor, 2] - delta[anchor, 0]),
                         'height_delta_input_px': float(delta[anchor, 3] - delta[anchor, 1])})
        own = np.argsort(-scores, kind='stable')[:20]
        for rank in range(20):
            top.append({'precision': mode, 'rank': rank + 1, 'own_anchor': int(own[rank]),
                        'own_score': float(scores[own[rank]]), 'ort_ranked_anchor': int(order[rank]),
                        'score_at_ort_ranked_anchor': float(scores[order[rank]])})
    for filename, values in [('anchors.csv', rows), ('top20.csv', top)]:
        with (folder / filename).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)


def plots(name, arrays):
    folder = OUT / 'review'
    reference, ref_scores = arrays['ort']
    foreground = ref_scores > np.float32(.3)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    ranked = np.argsort(-ref_scores, kind='stable')[:20]
    for mode, (boxes, scores) in arrays.items():
        axes[0, 0].hist(scores, bins=np.linspace(0, 1, 101), histtype='step', label=mode, color=COLORS[mode], log=True)
        axes[0, 1].plot(np.arange(1, 21), scores[ranked], label=mode, color=COLORS[mode])
        if mode != 'ort':
            delta = boxes.astype(np.float64) - reference
            center = np.linalg.norm((delta[:, :2] + delta[:, 2:]) / 2, axis=1)
            axes[1, 0].plot(np.arange(2100), center, label=mode, color=COLORS[mode], linewidth=.6, alpha=.8)
            if foreground.any():
                values = np.sort(center[foreground])
                axes[1, 1].step(values, np.arange(1, len(values)+1)/len(values), label=mode, color=COLORS[mode])
    axes[0, 0].set(title='All 2100 score anchors', xlabel='Score', ylabel='Count (log)')
    axes[0, 1].set(title='Same anchors: ORT top 20', xlabel='ORT score rank', ylabel='Score')
    axes[1, 0].set(title='Center error by anchor vs ORT', xlabel='Anchor index', ylabel='Input pixels')
    axes[1, 0].set_yscale('symlog', linthresh=.01)
    axes[1, 1].set(title='ORT foreground center error ECDF', xlabel='Input pixels', ylabel='Cumulative fraction')
    for ax in axes.flat:
        ax.grid(alpha=.2)
        if ax.lines or ax.patches:
            ax.legend()
    fig.suptitle(name + ' - independent Score / Bbox outputs')
    fig.savefig(folder / (name + '-branches.png'), dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for panel_index, (title, mask) in enumerate([('All anchors', np.ones(2100, dtype=bool)), ('ORT score > 0.3', foreground)]):
        for i, mode in enumerate([m for m in arrays if m != 'ort']):
            if mask.any():
                delta = np.abs(arrays[mode][0][mask].astype(np.float64) - reference[mask])
                axes[panel_index].bar(np.arange(4)+i*.22, delta.mean(axis=0), width=.22, label=mode, color=COLORS[mode])
        axes[panel_index].set(title=title, ylabel='Coordinate MAE (input px)', xticks=np.arange(4)+.22, xticklabels=['x1','y1','x2','y2'])
        axes[panel_index].set_yscale('symlog', linthresh=.001)
        if mask.any():
            axes[panel_index].legend()
    fig.savefig(folder / (name + '-bbox-axes.png'), dpi=150)
    plt.close(fig)


def html_section(case, result, arrays, reason):
    name = case['id']
    plots(name, arrays)
    save_raw_and_tables(name, arrays)
    table = '<table><tr><th>精度</th><th>max / mean / P95 score</th><th>anchor数 &gt;.05/.1/.2/.3</th><th>NMS后框数 .05/.1/.2/.3</th></tr>'
    for mode in arrays:
        score = result['score'][mode]
        counts = '/'.join(str(score['above'][str(t)]) for t in THRESHOLDS)
        final_counts = '/'.join(str(result['diagnostic_nms_counts'][mode][str(t)]) for t in THRESHOLDS)
        table += f'<tr><td>{mode}</td><td>{score["maximum"]:.6f} / {score["mean"]:.6f} / {score["p95"]:.6f}</td><td>{counts}</td><td>{final_counts}</td></tr>'
    table += '</table>'
    canvases = []
    image = cv2.imread(case['image'])
    for mode, (boxes, scores) in arrays.items():
        canvas = image.copy()
        for row in postprocess(boxes, scores, case['ratio']):
            cv2.rectangle(canvas, tuple(np.rint(row[:2]).astype(int)), tuple(np.rint(row[2:4]).astype(int)), (0, 180, 255), 2)
        filename = name + '-' + mode + '.jpg'
        assert cv2.imwrite(str(OUT / 'review' / filename), canvas)
        canvases.append(f'<figure><figcaption>{mode} 正式阈值0.3</figcaption><img src="{filename}"></figure>')
    return f'<section><h2>{name}</h2><p>{reason}</p>{table}<div class="grid">'+''.join(canvases)+f'''</div>
<img class="plot" src="{name}-branches.png"><img class="plot" src="{name}-bbox-axes.png">
<p><a href="../raw-selected/{name}/anchors.csv">逐anchor CSV</a> · <a href="../raw-selected/{name}/top20.csv">Top20 CSV</a></p></section>'''


def main():
    identities = verify_sources()
    (OUT / 'review').mkdir(exist_ok=True)
    cases = json.loads((ROOT / 'validation/h0/cases.json').read_text())['samples']
    arrays_by_id = {}
    records = []
    for case in cases:
        name = case['id']
        gold = np.load(ROOT / 'validation/h0' / (name + '.npz'))
        arrays = {'ort': (gold['boxes'].reshape(2100, 4), gold['scores'].reshape(2100))}
        for mode in ['fp32', 'fp16']:
            arrays[mode] = load_raw(ROOT / 'validation/h1-h2' / (mode+'-tensor'), name)
        arrays['int8'] = load_raw(ROOT / 'validation/h3-int8/tensor', name)
        arrays_by_id[name] = arrays
        records.append(analyze_sample(case, arrays))
    selected, reasons = representatives(records)
    sections = []
    for name in selected:
        case = next(c for c in cases if c['id'] == name)
        result = next(r for r in records if r['sample_id'] == name)
        sections.append(html_section(case, result, arrays_by_id[name], '；'.join(reasons[name])))
    calibration = []
    for case in json.loads((OUT / 'calibration-cases.json').read_text())['samples']:
        gold = np.load(OUT / 'calibration-ort' / (case['id'] + '.npz'))
        arrays = {'ort': (gold['boxes'].reshape(2100, 4), gold['scores'].reshape(2100)),
                  'int8': load_raw(OUT / 'calibration-int8', case['id'])}
        result = analyze_sample(case, arrays)
        calibration.append(result)
        sections.append(html_section(case, result, arrays, case['selection_reason']))
    all_arrays = {mode: tuple(np.concatenate([arrays_by_id[c['id']][mode][i] for c in cases]) for i in [0, 1]) for mode in MODES}
    foreground = all_arrays['ort'][1] > np.float32(.3)
    aggregate = {'anchors': len(foreground), 'ort_foreground_anchors': int(foreground.sum()), 'score': {}, 'bbox_vs_ort_input_px': {}}
    for mode in MODES:
        aggregate['score'][mode] = score_statistics(all_arrays[mode][1])
        aggregate['score'][mode]['at_ort_foreground'] = magnitude(all_arrays[mode][1][foreground])
        if mode != 'ort':
            aggregate['bbox_vs_ort_input_px'][mode] = {
                'all_anchors': bbox_statistics(all_arrays['ort'][0], all_arrays[mode][0], 1.0),
                'ort_foreground_anchors': bbox_statistics(all_arrays['ort'][0][foreground], all_arrays[mode][0][foreground], 1.0)}
    # 聚合时ratio不统一，只报告输入空间；删去会被误解成原图像素的字段。
    for groups in aggregate['bbox_vs_ort_input_px'].values():
        for stats in groups.values():
            for key in ['center_source_px','width_delta_source_px','height_delta_source_px']:
                stats.pop(key, None)
    report = {'identity_sha256': identities, 'selected_development': selected, 'selection_reasons': reasons,
              'development_images': 46, 'development': records, 'calibration_samples': calibration,
              'aggregate_development': aggregate, 'formal_threshold_unchanged': 0.3, 'validation_used': False,
              'scope': 'Output branch diagnosis, not causal ordering of internal layers. Calibration subset is not an independent accuracy estimate.',
              'calibration_totals': {mode: sum(r['diagnostic_nms_counts'][mode]['0.3'] for r in calibration) for mode in ['ort','int8']}}
    report_path = ROOT / 'benchmarks/h3-branch-analysis.json'
    write_json(report_path, report)
    html = '''<!doctype html><meta charset="utf-8"><title>RTMDet分支诊断</title>
<style>body{font:16px system-ui;margin:24px;background:#edf2f7}section{background:white;padding:20px;margin:24px 0}table{border-collapse:collapse;width:100%}td,th{padding:8px;border-bottom:1px solid #ddd;text-align:left}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}figure{margin:0}img{max-width:100%}.plot{width:100%;max-width:1400px}@media(max-width:900px){.grid{grid-template-columns:repeat(2,1fr)}}</style>
<h1>RTMDet INT8：校准样本与Score/Bbox独立诊断</h1>
<p>开发统计覆盖46图；下方展示按客观规则选出的代表样本，然后展示9张固定抽样校准图。校准图不计入开发集指标。</p>
<p>原始输出按相同anchor索引比较，不把INT8低分点排除。前景子集由ORT score&gt;0.3定义。直方图共用100个分箱；Top20曲线固定ORT的anchor，独立排名见CSV。误差为320×320输入坐标，原图换算见JSON/逐样本统计。</p>
<p>0.05/0.1/0.2仅作诊断计数；正式阈值仍为0.3。下面原图始终使用正式阈值。输出混合实验不对应真实engine；不能从末端误差判断哪一层先崩溃。</p>'''
    (OUT / 'review/index.html').write_text(html + ''.join(sections))
    write_json(OUT / 'analysis-complete.json', {
        'report_sha256': digest(report_path), 'source_identity_sha256': identities,
        'outputs_sha256': {str(p.relative_to(OUT)): digest(p) for folder in ['review','raw-selected'] for p in (OUT / folder).rglob('*') if p.is_file()}
    })
    print('Selected development:', selected)
    print('Calibration counts:', report['calibration_totals'])
    print('Development foreground:', aggregate['ort_foreground_anchors'])
    for mode in ['fp32', 'fp16', 'int8']:
        print(mode, 'foreground score', aggregate['score'][mode]['at_ort_foreground'],
              'center input error', aggregate['bbox_vs_ort_input_px'][mode]['ort_foreground_anchors']['center_input_px'])


if __name__ == '__main__':
    main()
