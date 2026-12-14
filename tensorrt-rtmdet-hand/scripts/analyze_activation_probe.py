# 比较四精度中间Activation与同精度原engine末端输出，明确观测扰动边界。
import json
from collections import Counter
import os
from pathlib import Path
import numpy as np
os.environ.setdefault('MPLCONFIGDIR', '/tmp/rtmdet-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from detector_reference import ROOT, digest, write_json, postprocess
from prepare_activation_probe import OUT
from capture_activation_probe import resumed, raw_checked, check_inputs
from activation_metrics import metrics
from validate_int8 import load_raw, layer_category
from validate_stages import match


def summarize(values):
    valid = [v for v in values if v is not None and np.isfinite(v)]
    if not valid:
        return {'defined': 0, 'undefined': len(values)}
    return {'defined': len(valid), 'undefined': len(values)-len(valid),
            'min': float(np.min(valid)), 'median': float(np.median(valid)),
            'p95': float(np.quantile(valid, .95)), 'max': float(np.max(valid))}


def plot_value(summary):
    # 全零特征的Cosine无定义，图上留空而不是伪造为1或中断报告。
    return summary.get('median', float('nan'))


def main():
    from analyze_int8_branches import verify_sources
    baseline_identities = verify_sources()
    check_inputs()
    required = ['ort-complete.json']
    required += [mode+suffix for mode in ['fp32','fp16','int8'] for suffix in ['-build-complete.json','-pilot-complete.json','-full-complete.json']]
    for name in required:
        if not resumed(OUT/name):
            raise ValueError('Incomplete stage: '+name)
    config = json.loads((OUT/'full.json').read_text())
    records = []
    final_drift = []
    for sample in config['samples']:
        name = sample['id']
        arrays = {mode: {o['name']: raw_checked(OUT/('ort' if mode=='ort' else mode+'-full'), sample, o)
                        for o in config['outputs']} for mode in ['ort','fp32','fp16','int8']}
        for output in config['outputs']:
            tensor = output['name']
            row = {'sample': name, 'tensor': tensor, 'label': output['file'], 'vs_ort': {}}
            for mode in ['fp32','fp16','int8']:
                row['vs_ort'][mode] = metrics(arrays['ort'][tensor], arrays[mode][tensor])
            row['int8_vs_trt_fp32'] = metrics(arrays['fp32'][tensor], arrays['int8'][tensor])
            records.append(row)
        for mode in ['ort','fp32','fp16','int8']:
            if mode == 'ort':
                original = np.load(ROOT/'validation/h0'/(name+'.npz'))
                boxes, scores = original['boxes'], original['scores']
            else:
                folder = ROOT/('validation/h3-int8/tensor' if mode=='int8' else 'validation/h1-h2/'+mode+'-tensor')
                boxes, scores = load_raw(folder, name)
            actual_boxes, actual_scores = arrays[mode]['1442'], arrays[mode]['1415']
            old = postprocess(boxes, scores, sample['ratio'])
            new = postprocess(actual_boxes, actual_scores, sample['ratio'])
            ort_boxes = postprocess(arrays['ort']['1442'], arrays['ort']['1415'], sample['ratio'])
            final_drift.append({'sample': name, 'mode': mode,
                'bbox': metrics(boxes.reshape(1,2100,4), actual_boxes),
                'score': metrics(scores.reshape(1,2100,1), actual_scores),
                'vs_original_same_precision': match(old, new, max(sample['width'],sample['height'])),
                'vs_ort_detections': match(ort_boxes, new, max(sample['width'],sample['height']))})
    summary = []
    keys = ['mae','rmse','max_abs','relative_l2','cosine','reference_min','reference_max',
            'actual_min','actual_max','reference_mean','actual_mean','reference_std','actual_std']
    for output in config['outputs']:
        subset = [r for r in records if r['tensor']==output['name']]
        row = {'tensor': output['name'], 'label': output['file'], 'shape': output['shape'], 'vs_ort': {}}
        for mode in ['fp32','fp16','int8']:
            row['vs_ort'][mode] = {k: summarize([r['vs_ort'][mode][k] for r in subset]) for k in keys}
        row['int8_vs_trt_fp32'] = {k: summarize([r['int8_vs_trt_fp32'][k] for r in subset]) for k in keys}
        summary.append(row)
    totals = {}
    for mode in ['ort','fp32','fp16','int8']:
        rows = [r for r in final_drift if r['mode']==mode]
        totals[mode] = {k: sum(r['vs_ort_detections'][k] for r in rows) for k in ['reference_count','actual_count','missing','extra']}
        totals[mode]['bbox_vs_original_max_abs'] = max(r['bbox']['max_abs'] for r in rows)
        totals[mode]['score_vs_original_max_abs'] = max(r['score']['max_abs'] for r in rows)
    inspectors = {}
    for mode in ['fp32', 'fp16', 'int8']:
        layers = json.loads((OUT/(mode+'.engine.layers.json')).read_text())['Layers']
        counts = Counter(layer_category([v.get('Format/Datatype', '') for v in layer.get('Inputs', [])+layer.get('Outputs', [])]) for layer in layers)
        inspectors[mode] = {'layers': len(layers), 'visible_io_format_counts': dict(counts)}
    if not any('INT8' in key for key in inspectors['int8']['visible_io_format_counts']):
        raise ValueError('Diagnostic INT8 inspector contains no INT8 formats')
    report = {'inspectors': inspectors, 'source_completion_sha256': {n: digest(OUT/n) for n in required},
              'baseline_identities': baseline_identities,
              'analysis_sha256': digest(Path(__file__)), 'metrics_sha256': digest(ROOT/'scripts/activation_metrics.py'),
              'samples': len(config['samples']), 'formal_threshold': .3, 'validation_used': False,
              'summary': summary, 'per_sample': records, 'final_drift': final_drift, 'totals': totals,
              'limitation': 'Exposing outputs changes fusion and precision; these are diagnostic engine observations, not original engine internal facts.'}
    report_path = ROOT/'benchmarks/h3-activation.json'
    write_json(report_path, report)
    review = OUT/'review'
    review.mkdir(exist_ok=True)
    probes = summary[2:]
    fig, axes = plt.subplots(2, 1, figsize=(15,9), constrained_layout=True)
    labels = [r['label']+' / '+r['tensor'] for r in probes]
    for mode in ['fp32','fp16','int8']:
        axes[0].plot(range(len(probes)), [plot_value(r['vs_ort'][mode]['relative_l2']) for r in probes], marker='o', label=mode)
        axes[1].plot(range(len(probes)), [plot_value(r['vs_ort'][mode]['cosine']) for r in probes], marker='o', label=mode)
    axes[0].set_yscale('symlog', linthresh=1e-5)
    axes[0].set_ylabel('Relative L2 (per-image median)')
    axes[1].set_ylabel('Cosine (per-image median)')
    for ax in axes:
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=35, ha='right')
        ax.legend()
        ax.grid(alpha=.2)
    fig.suptitle('Diagnostic engines vs ORT — parallel scales are not sequential layers')
    fig.savefig(review/'activation-errors.png', dpi=150)
    plt.close(fig)
    table = '<table><tr><th>Tensor / 位置</th><th>精度</th><th>MAE中位</th><th>RMSE中位</th><th>MaxAbs最坏</th><th>RelL2中位 / P95</th><th>Cosine中位 / 最低</th></tr>'
    for r in summary:
        for mode in ['fp32','fp16','int8']:
            s = r['vs_ort'][mode]
            table += f'<tr><td>{r["tensor"]} / {r["label"]}</td><td>{mode}</td><td>{s["mae"]["median"]:.6g}</td><td>{s["rmse"]["median"]:.6g}</td><td>{s["max_abs"]["max"]:.6g}</td><td>{s["relative_l2"].get("median")} / {s["relative_l2"].get("p95")}</td><td>{s["cosine"].get("median")} / {s["cosine"].get("min")}</td></tr>'
    html = '<!doctype html><meta charset="utf-8"><title>RTMDet Activation诊断</title><style>body{font:16px system-ui;margin:25px}td,th{padding:8px;border-bottom:1px solid #ddd}table{border-collapse:collapse}img{max-width:100%}</style><h1>H3.1-B 四精度Activation诊断</h1>'
    html += '<p>46张开发图，13个中间输出＋2个最终输出。所有数值来自独立诊断engine；并行尺度不是串行模块。正式阈值仍为0.3，validation未使用。</p><p><a href="../../../benchmarks/h3-activation.json">完整逐图指标、分布统计与观测扰动JSON</a></p>'
    html += '<h2>最终输出扰动和检测数量</h2><pre>'+json.dumps(totals,indent=2)+'</pre><img src="activation-errors.png">'+table+'</table>'
    (review/'index.html').write_text(html)
    write_json(OUT/'analysis-complete.json', {'report_sha256': digest(report_path),
                'files': {str(p): digest(p) for p in review.glob('*')}, 'sources': report['source_completion_sha256']})
    print(json.dumps(totals, indent=2))
    for r in probes:
        print(r['label'], 'INT8 relativeL2', r['vs_ort']['int8']['relative_l2'], 'cosine',r['vs_ort']['int8']['cosine'])


if __name__ == '__main__':
    main()
