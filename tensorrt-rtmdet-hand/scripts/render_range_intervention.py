# 从已核验D1/D2结果绘制检测恢复、前景分数、回归误差和范围倍率图。
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from detector_reference import ROOT, digest, write_json
from run_range_intervention import OUT


def main():
    report_path = ROOT / 'benchmarks/h3-range-intervention.json'
    report = json.loads(report_path.read_text())
    complete = json.loads((OUT / 'analysis-complete.json').read_text())
    assert complete['report_sha256'] == digest(report_path)
    modes = ['fp32', 'fp16', 'entropy', 'minmax', 'd1', 'd2']
    x = np.arange(len(modes))
    figure, axes = plt.subplots(
        2,
        2,
        figsize=(14, 9)
    )
    matched = [report['summary'][mode]['matched'] for mode in modes]
    extra = [report['summary'][mode]['extra'] for mode in modes]
    axes[0, 0].bar(x, matched, label='Matched vs ORT')
    axes[0, 0].bar(x, extra, bottom=matched, label='Extra vs ORT', color='#de7859')
    axes[0, 0].axhline(55, color='black', linestyle='--', label='55 ORT boxes')
    axes[0, 0].set_title('Detection matching: IoU >= 0.5')
    axes[0, 0].legend()
    scores = [report['branches'][mode]['fixed_foreground_scores']['mean'] for mode in modes]
    axes[0, 1].bar(x, scores)
    axes[0, 1].axhline(report['branches']['ort']['fixed_foreground_scores']['mean'], color='black', linestyle='--', label='ORT foreground mean')
    axes[0, 1].set_title('Mean score on 575 fixed ORT foreground anchors')
    axes[0, 1].legend()
    for metric in ['mean', 'p95', 'max']:
        values = [report['branches'][mode]['fixed_foreground_boxes']['center_input_px'][metric] for mode in modes]
        axes[1, 0].plot(x, values, marker='o', label=metric)
    axes[1, 0].set_yscale('log')
    axes[1, 0].set_title('Foreground bbox center error (320x320 input px)')
    axes[1, 0].legend()
    for axis in [axes[0, 0], axes[0, 1], axes[1, 0]]:
        axis.set_xticks(x)
        axis.set_xticklabels([mode.upper() for mode in modes])
        axis.grid(axis='y', alpha=.2)
    configs = [json.loads((OUT / mode / 'config.json').read_text()) for mode in ['d1', 'd2']]
    ratios = [right['R'] / left['R'] for left, right in zip(configs[0]['ranges'], configs[1]['ranges'])]
    axes[1, 1].plot(sorted(ratios), marker='.', linewidth=1)
    axes[1, 1].axhline(1, color='black', linestyle='--')
    axes[1, 1].set_yscale('log')
    axes[1, 1].set_title('128 requested ranges: sorted D2 / D1 ratio')
    axes[1, 1].set_xlabel('Sorted range index (not graph order)')
    figure.suptitle('RTMDet-Hand D1/D2: development consistency, not GT accuracy')
    figure.tight_layout()
    figures = OUT / 'figures'
    figures.mkdir(exist_ok=True)
    target = figures / 'comparison.png'
    figure.savefig(
        target,
        dpi=150
    )
    plt.close(figure)
    write_json(OUT / 'figures-complete.json', {'report_sha256': digest(report_path), 'figure_sha256': digest(target), 'script_sha256': digest(__file__)})


if __name__ == '__main__':
    main()
