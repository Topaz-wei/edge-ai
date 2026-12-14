# 将精确离线 QDQ 统计生成 range 曲线、逐通道对照和可审阅 HTML；不参与候选选择。
import html
import json
import os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR', '/tmp/rtmdet-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from detector_reference import ROOT, digest, write_json
from scale_study_audit import audit

OUT = ROOT / 'validation/h3-scale-study'


def main():
    audit()
    source = OUT / 'results.json'
    report = json.loads(source.read_text())
    review = OUT / 'review'
    review.mkdir(exist_ok=True)
    page = ['<!doctype html><html lang="zh"><meta charset="utf-8"><title>H3.2-B Scale Study</title>',
            '<style>body{font:16px sans-serif;max-width:1250px;margin:30px auto;line-height:1.6}img{width:100%}table{border-collapse:collapse}td,th{padding:7px;border:1px solid #aaa}</style>',
            '<h1>H3.2-B：离线 Scale Study</h1>',
            '<p>完整 285 calibration / 46 development。所有 range 仅由 calibration 选择。曲线每一点均对全部元素精确 QDQ，不采用直方图近似。</p>',
            '<p>主干：Input → Stem (702→706→710) → Stage1 (714→…→752) → Stage2/3/4 → 双向 Neck → 三尺度分类/回归 Head → Score/Bbox。此处仅分析前端五个真实 INT8 边界。</p>',
            '<p>R=127s，QDQ=round-to-even(clip(x/s,-128,127))×s。超界比例指参考值落在 [-128s,127s] 外。孤立 QDQ 不包含上游误差、权重量化或融合；不能推断检测恢复。</p>']
    summary_rows = []
    for tensor in report['tensors']:
        candidates = tensor['candidates']
        best = next(row for row in candidates if row['name'] == tensor['best_name'])
        current = candidates[0]
        oracle = tensor['oracle']
        sorted_candidates = sorted(candidates, key=lambda row: row['ranges'][0])
        fig, axes = plt.subplots(2, 3, figsize=(16, 8))
        for ax, metric in zip(axes.flat, ['relative_l2', 'rmse', 'mae', 'cosine', 'sqnr_db', 'outside_grid_fraction']):
            for split in ['calibration', 'development']:
                ax.plot([row['ranges'][0] for row in sorted_candidates], [row[split][metric] for row in sorted_candidates], '.-', label=split)
            ax.axvline(current['ranges'][0], color='red', linestyle=':', label='Entropy R')
            ax.axvline(best['ranges'][0], color='green', linestyle='--', label='Cal selected R')
            ax.set_xscale('log')
            if metric in ['relative_l2', 'rmse', 'mae']:
                ax.set_yscale('log')
            ax.set_xlabel('R (calibration candidates)')
            ax.set_title(metric)
            ax.grid(alpha=.25)
        axes[0, 0].legend(fontsize=8)
        fig.suptitle(f'Tensor {tensor["tensor"]}: exact full-element isolated QDQ')
        fig.tight_layout()
        fig.savefig(review / f'{tensor["tensor"]}-sweep.png', dpi=140)
        plt.close(fig)
        fig, axes = plt.subplots(2, 2, figsize=(15, 8))
        for row_index, split in enumerate(['calibration', 'development']):
            for column, metric in enumerate(['relative_l2', 'mae']):
                ax = axes[row_index, column]
                for label, record in [('Entropy', current), ('Best per-tensor', best), ('Per-channel oracle', oracle)]:
                    values = [channel[metric] for channel in record[split]['channels']]
                    ax.plot(values, '.-', label=label)
                ax.set_title(f'{split}: channel {metric}')
                ax.set_xlabel('Channel index')
                ax.set_yscale('symlog', linthresh=.001)
                ax.grid(alpha=.25)
                ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(review / f'{tensor["tensor"]}-channels.png', dpi=140)
        plt.close(fig)
        page.append(f'<h2>{tensor["tensor"]} — {html.escape(tensor["label"])}</h2>')
        page.append('<table><tr><th>策略</th><th>R</th><th>Cal RelL2</th><th>Dev RelL2</th><th>Cal SQNR dB</th><th>Cal 超界</th></tr>')
        for label, record in [('Entropy', current), ('Best per-tensor: ' + best['name'], best), ('Per-channel candidate oracle', oracle)]:
            r = record['ranges']
            range_text = f'{min(r):.5g}…{max(r):.5g}' if min(r) != max(r) else f'{r[0]:.6g}'
            page.append(f'<tr><td>{label}</td><td>{range_text}</td><td>{record["calibration"]["relative_l2"]:.6f}</td><td>{record["development"]["relative_l2"]:.6f}</td><td>{record["calibration"]["sqnr_db"]:.3f}</td><td>{record["calibration"]["outside_grid_fraction"]:.4%}</td></tr>')
        page.append(f'</table><img src="{tensor["tensor"]}-sweep.png"><img src="{tensor["tensor"]}-channels.png">')
        page.append('<details><summary>全部固定 per-tensor 候选数值</summary><table><tr><th>候选</th><th>R</th><th>Cal RelL2</th><th>Dev RelL2</th><th>Cal 超界</th><th>Dev 超界</th></tr>')
        for record in candidates:
            page.append(f'<tr><td>{record["name"]}</td><td>{record["ranges"][0]:.6g}</td><td>{record["calibration"]["relative_l2"]:.6f}</td><td>{record["development"]["relative_l2"]:.6f}</td><td>{record["calibration"]["outside_grid_fraction"]:.5%}</td><td>{record["development"]["outside_grid_fraction"]:.5%}</td></tr>')
        page.append('</table></details>')
        summary_rows.append({'tensor': tensor['tensor'], 'entropy': current, 'best': best, 'oracle': oracle})
    page.append('<h2>Weight QDQ：按输出通道 absmax/127</h2><table><tr><th>Conv</th><th>RelL2</th><th>MAE</th><th>Cosine</th><th>SQNR dB</th></tr>')
    for row in report['weights']:
        m = row['metrics']
        page.append(f'<tr><td>{row["node"]}</td><td>{m["relative_l2"]:.6f}</td><td>{m["mae"]:.6g}</td><td>{m["cosine"]:.8f}</td><td>{m["sqnr_db"]:.3f}</td></tr>')
    page.append('</table><p>Weight 使用 ONNX initializer 的孤立近似，不是 TensorRT 已量化权重导出。偏置不量化。Oracle 是有限候选下界参考，不是可直接部署的 activation 模式。</p></html>')
    (review / 'index.html').write_text('\n'.join(page))
    write_json(ROOT / 'benchmarks/h3-scale-study.json', {
        'results_sha256': digest(source), 'input_lock_sha256': report['input_lock_sha256'],
        'source_audit_sha256': digest(OUT / 'source-audit.json'),
        'selection': report['selection'], 'calibration': 285, 'development': 46, 'validation_used': False,
        'tensors': summary_rows, 'weights': report['weights'],
        'artifacts': str(OUT), 'render_script_sha256': digest(Path(__file__))
    })
    write_json(OUT / 'complete.json', {'results_sha256': digest(source),
               'files': {str(path): digest(path) for path in sorted(review.iterdir())}})
    print(review / 'index.html')


if __name__ == '__main__':
    main()
