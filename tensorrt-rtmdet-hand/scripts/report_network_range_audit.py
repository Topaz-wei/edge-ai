# 汇总全网络孤立 QDQ 排名、覆盖率、MSE 选参来源与逐 Tensor 可视化，不修改 Engine。
import csv
import html
import json
import os
import multiprocessing
from pathlib import Path
import numpy as np
os.environ.setdefault('MPLCONFIGDIR', '/tmp/rtmdet-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from detector_reference import ROOT, digest, write_json
from network_range_inventory import OUT
from run_network_range_audit import verify_sources


def controls(row):
    return {candidate['name']: candidate for candidate in row['exact_candidates']}


def figures(row):
    name = row['tensor']
    current = controls(row)['entropy']
    best = row['best']
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for split, color in [('calibration', 'tab:blue'), ('development', 'tab:orange')]:
        histogram = row['statistics'][split]['signed_histogram']
        edges = np.array(histogram['edges'])
        counts = np.array(histogram['counts'])
        # 两个split的bin宽度不同，除以宽度后比较概率密度，避免视觉比例偏差。
        axes[0, 0].plot((edges[:-1] + edges[1:])/2, counts/(counts.sum()*np.diff(edges)), label=split, color=color)
        approximate = sorted(row['approximate_candidates'], key=lambda c: c['R'])
        axes[0, 1].plot([c['R'] for c in approximate], [c[split]['relative_l2'] for c in approximate], '-', label=split+' histogram', color=color)
        axes[0, 1].scatter([c['R'] for c in row['exact_candidates']], [c[split]['relative_l2'] for c in row['exact_candidates']], marker='x', color=color, label=split+' exact')
        axes[1, 0].plot([c['relative_l2'] for c in current[split]['channels']], ':', color=color, label=split+' Entropy')
        axes[1, 0].plot([c['relative_l2'] for c in best[split]['channels']], '-', color=color, label=split+' MSE selected')
        axes[1, 1].plot(row['statistics'][split]['channel_entropy_outside_fraction'], color=color, label=split)
    axes[0, 0].set_yscale('log')
    axes[0, 0].set_title('Reference activation distribution (512 display bins)')
    axes[0, 0].set_ylabel('Probability density')
    for radius, label, color in [(current['R'], 'Entropy R', 'red'), (best['R'], 'MSE R', 'green')]:
        axes[0, 0].axvline(radius, linestyle='--', color=color, label=label)
        axes[0, 1].axvline(radius, linestyle='--', color=color)
    minmax = controls(row).get('minmax_cache')
    if minmax is not None:
        axes[0, 0].axvline(minmax['R'], linestyle=':', color='purple', label='MinMax R')
        axes[0, 1].axvline(minmax['R'], linestyle=':', color='purple')
    axes[0, 1].set_xscale('log')
    axes[0, 1].set_yscale('log')
    axes[0, 1].set_title('Range vs isolated QDQ Relative L2')
    axes[0, 1].set_xlabel('R = 127 * scale')
    axes[1, 0].set_yscale('symlog', linthresh=.001)
    axes[1, 0].set_title('Per-channel isolated QDQ Relative L2')
    axes[1, 1].set_title('Per-channel reference outside Entropy grid fraction')
    for ax in axes.flat:
        ax.grid(alpha=.2)
        ax.legend(fontsize=7)
    fig.suptitle(f'{name} / {row["module"]}; calibration-only finite-candidate MSE selection')
    fig.tight_layout()
    fig.savefig(OUT / 'figures' / (name + '.png'), dpi=110)
    plt.close(fig)


def main():
    manifest = json.loads((OUT / 'manifest.json').read_text())
    completion = json.loads((OUT / 'complete.json').read_text())
    verify_sources(manifest)
    if completion['manifest_sha256'] != digest(OUT / 'manifest.json') or completion['runner_lock_sha256'] != digest(OUT / 'runner-lock.json'):
        raise ValueError('Provenance mismatch')
    for file, key in [('sweep/per_tensor_results.json', 'results_sha256'), ('sweep/selected_ranges.json', 'selected_ranges_sha256'), ('sweep/oracle_results.json', 'oracles_sha256')]:
        if digest(OUT / file) != completion[key]:
            raise ValueError('Results changed')
    for path, expected in json.loads((OUT / 'runner-lock.json').read_text())['scripts'].items():
        if digest(Path(path)) != expected:
            raise ValueError('Computation script changed')
    data = json.loads((OUT / 'sweep/per_tensor_results.json').read_text())
    inventory = json.loads((OUT / 'tensor_inventory.json').read_text())
    oracles = json.loads((OUT / 'sweep/oracle_results.json').read_text())
    if {r['tensor'] for r in data} != {t['tensor'] for t in manifest['targets']}:
        raise ValueError('Incomplete audited boundaries')
    captures = {}
    for path in (OUT / 'graphs').glob('*-capture.json'):
        record = json.loads(path.read_text())
        graph = path.with_name(path.name.replace('-capture.json', '.onnx'))
        if digest(graph) != record['graph_sha256'] or not record['final_outputs_equal_reference']:
            raise ValueError('Diagnostic graph identity or final output check failed')
        if record['calibration'] != 285 or record['development'] != 46:
            raise ValueError('Incomplete capture')
        captures.update(record['files'])
    for row in data:
        for split, sha in row['raw_sha256'].items():
            path = OUT / 'raw' / f'{split}_{row["tensor"]}.npy'
            if captures.get(str(path)) != sha or (path.exists() and digest(path) != sha):
                raise ValueError('Activation identity mismatch')
    expected_oracles = {r['tensor'] for r in sorted(data, key=lambda r: r['best']['calibration']['relative_l2'] or 0., reverse=True)[:5]}
    if {o['tensor'] for o in oracles} != expected_oracles:
        raise ValueError('Oracle selection is not calibration residual top5')
    for oracle in oracles:
        row = next(r for r in data if r['tensor'] == oracle['tensor'])
        if oracle['calibration']['squared_error'] > row['best']['calibration']['squared_error'] * (1 + 1e-12):
            raise ValueError('Oracle worse than included per-tensor candidate')
    (OUT / 'rankings').mkdir(exist_ok=True)
    (OUT / 'figures').mkdir(exist_ok=True)
    ranking = []
    screening_errors = []
    for row in data:
        exact = controls(row)
        best = min(row['exact_candidates'], key=lambda c: c['calibration']['squared_error'])
        if best != row['best']:
            raise ValueError('Selection not calibration SSE minimum')
        entropy = exact['entropy']
        e, b = entropy['calibration']['relative_l2'], best['calibration']['relative_l2']
        ranking.append({'tensor': row['tensor'], 'module': row['module'], 'entropy_rel_l2': e, 'selected_rel_l2': b,
                        'entropy_calibration_mse': entropy['calibration']['squared_error'] / row['statistics']['calibration']['elements'],
                        'selected_calibration_mse': best['calibration']['squared_error'] / row['statistics']['calibration']['elements'],
                        'gain': e/b if e is not None and b else None,
                        'entropy_outside_fraction': entropy['calibration']['outside_grid_fraction'],
                        'entropy_R': entropy['R'], 'selected_R': best['R'], 'selected_candidate': best['name'],
                        'development_entropy_rel_l2': entropy['development']['relative_l2'],
                        'development_selected_rel_l2': best['development']['relative_l2'],
                        'minmax_cache_cal_rel_l2': exact.get('minmax_cache', exact['absmax'])['calibration']['relative_l2']})
        for candidate in row['exact_candidates']:
            approximate = next(c for c in row['approximate_candidates'] if c['name'] == candidate['name'])
            exact_error = candidate['calibration']['relative_l2']
            if exact_error:
                screening_errors.append(abs(approximate['calibration']['relative_l2'] - exact_error) / exact_error)
    # 每个Tensor绘图相互独立，使用有限CPU进程缩短报告生成时间。
    with multiprocessing.get_context('fork').Pool(4) as pool:
        pool.map(figures, data)
    sorts = {'entropy_error': 'entropy_rel_l2', 'optimization_gain': 'gain', 'residual_error': 'selected_rel_l2'}
    for filename, column in sorts.items():
        ordered = sorted(ranking, key=lambda r: r[column] or 0, reverse=True)
        with (OUT / 'rankings' / (filename + '.csv')).open('w') as file:
            writer = csv.DictWriter(file, fieldnames=list(ordered[0]))
            writer.writeheader()
            writer.writerows(ordered)
    fig, axes = plt.subplots(1, 3, figsize=(18, 7))
    for ax, (title, key) in zip(axes, sorts.items()):
        top = sorted(ranking, key=lambda r: r[key] or 0, reverse=True)[:20][::-1]
        ax.barh([r['tensor'] for r in top], [r[key] or 0 for r in top])
        ax.set_title(title+' (top 20)')
        ax.set_xlabel(key)
        ax.grid(axis='x', alpha=.2)
    fig.suptitle('Isolated QDQ rankings; NOT detector accuracy sensitivity rankings')
    fig.tight_layout()
    fig.savefig(OUT / 'figures/rankings.png', dpi=130)
    plt.close(fig)
    logical = {state: sum(r['onnx_value'] and r['status'] == state for r in inventory) for state in ['confirmed_int8', 'non_int8', 'unresolved']}
    severe = [r for r in ranking if r['gain'] is not None and r['gain'] >= 2 and r['entropy_rel_l2'] >= .05]
    adequate = [r for r in ranking if r['gain'] is not None and r['gain'] < 1.25 and r['entropy_rel_l2'] <= .02]
    summary = {'coverage': manifest['coverage'], 'logical_onnx_states': logical, 'tensor_count': len(data),
               'calibration': 285, 'development': 46, 'validation_used': False, 'engine_built': False,
               'screening_definition': 'descriptive only: large opportunity gain>=2 AND entropy RelL2>=0.05; small opportunity gain<1.25 AND entropy RelL2<=0.02; not accuracy gates',
               'large_opportunity_count': len(severe), 'small_opportunity_count': len(adequate),
               'selected_R_larger_count': sum(r['selected_R'] > r['entropy_R'] * (1+1e-6) for r in ranking),
               'development_improved_count': sum(r['development_selected_rel_l2'] < r['development_entropy_rel_l2'] for r in ranking),
               'development_worsened_count': sum(r['development_selected_rel_l2'] > r['development_entropy_rel_l2'] for r in ranking),
               'development_equal_count': sum(r['development_selected_rel_l2'] == r['development_entropy_rel_l2'] for r in ranking),
               'per_tensor_relative_l2_medians': {
                   key: float(np.median([r[key] for r in ranking if r[key] is not None]))
                   for key in ['entropy_rel_l2', 'selected_rel_l2', 'minmax_cache_cal_rel_l2', 'development_entropy_rel_l2', 'development_selected_rel_l2']
               },
               'histogram_checked_relative_error': {'median': float(np.median(screening_errors)), 'max': float(max(screening_errors))},
               'rankings': ranking, 'oracle_summary': [{k: v for k, v in o.items() if k not in ['candidate_ranges', 'candidate_calibration']} for o in oracles],
               'manifest_sha256': digest(OUT / 'manifest.json'), 'selected_ranges_sha256': digest(OUT / 'sweep/selected_ranges.json'),
               'results_sha256': completion['results_sha256'], 'report_script_sha256': digest(Path(__file__))}
    write_json(ROOT / 'benchmarks/h3-network-range-audit.json', summary)
    lines = ['# H3.2-C2 全网络量化范围审计', '',
             f'完成 {len(data)} 个可映射逻辑 INT8 边界的 285 calibration / 46 development 审计。未构建 Engine，未使用 final validation。', '',
             f'ONNX activation 共416个：Confirmed INT8 {logical["confirmed_int8"]}，Non-INT8 {logical["non_int8"]}，Unresolved {logical["unresolved"]}。',
             'Inspector 运行时名称与 ONNX 逻辑 Tensor 不是一一对应；不能把这里的覆盖率解释成覆盖全部内部 INT8 运算。743 是原 Entropy 的 FP16 边界，不纳入当前 sweep。', '',
             '模型结构：Input → Stem → Stage1/2/3/4 → 双向多尺度Neck → 三个并行尺度的分类/回归Head → Score/Bbox。模块归属按已核验ONNX出口landmark分组，不把并行分支理解为一条串行链。', '',
             '## MSE-selected per-tensor scale', '',
             '先按全量数据的65536-bin直方图，比较Entropy、MinMax cache、AbsMax、绝对值分位数和32点对数网格。直方图保存计数、一阶及二阶矩，以每bin均值模拟QDQ；跨量化网格边界时仍是近似。',
             'MSE(R) = sum((QDQ_R(x) - x)^2) / 元素数。对同一Tensor，元素数与参考能量不变，因此按SSE、MSE、RMSE或Relative L2选最小值等价。Cosine、MAE与开发集指标不参与本轮选择。CSV同时导出实际calibration MSE。',
             '取直方图calibration SSE前5，并强制加入Entropy/MinMax/AbsMax及已有前五Tensor精确best，然后逐元素FP64复核。最终选择仅依据calibration精确SSE；所有development结果只作冻结后的评价。',
             '有限候选、直方图筛选可能漏掉更优范围。因此应称“精确复核候选中的MSE最优”，不能称连续全局最优或全部候选都已精确计算。', '',
             f'已精确复核候选中，直方图Relative L2相对误差中位数为 {np.median(screening_errors):.3g}，最大为 {max(screening_errors):.3g}。', '',
             '## 整体观察', '',
             f'描述性筛选：{len(severe)} 个边界满足当前RelL2≥0.05且改善≥2倍；{len(adequate)} 个满足当前RelL2≤0.02且改善<1.25倍。这些只是汇总口径，不是精度门槛。',
             f'{summary["selected_R_larger_count"]} 个边界选择更大的R；{summary["development_improved_count"]} 个在development上的孤立误差降低。', '',
             f'development 中另外 {summary["development_worsened_count"]} 个变差、{summary["development_equal_count"]} 个不变。没有因此重新选参。', '',
             '## Entropy误差前十', '', '| Tensor | 模块 | Entropy RelL2 | MSE-selected | 倍数 | Dev selected |', '| --- | --- | ---: | ---: | ---: | ---: |']
    for row in sorted(ranking, key=lambda r: r['entropy_rel_l2'] or 0, reverse=True)[:10]:
        lines.append(f'| {row["tensor"]} | {row["module"]} | {row["entropy_rel_l2"]:.6f} | {row["selected_rel_l2"]:.6f} | {row["gain"]:.2f} | {row["development_selected_rel_l2"]:.6f} |')
    lines += ['', '## Oracle', '', '仅对calibration MSE-selected残余RelL2最大的5个Tensor开展逐通道搜索。候选包含统一MSE-selected范围，所以calibration oracle SSE不应更差；development无此保证。此oracle不是可直接部署的TensorRT activation模式。', '',
              '| Tensor | Cal oracle RelL2 | Dev oracle RelL2 |', '| --- | ---: | ---: |']
    for row in oracles:
        lines.append(f'| {row["tensor"]} | {row["calibration"]["relative_l2"]:.6f} | {row["development"]["relative_l2"]:.6f} |')
    lines += ['', '## 产物与边界', '',
              '`tensor_inventory.json`、`tensor_mapping.json` 包含全部关联状态及证据。`statistics/` 保存两组统计；`sweep/selected_ranges.json` 带来源与执行代码哈希，尚未应用Engine。',
              '`rankings/` 分别按Entropy误差、改善倍数和最佳残余误差排序。图表在 `figures/`，交互浏览入口 `index.html`。',
              '每组最多8个输出，只保留当前Oracle候选的原始数组；其余本轮临时数组删除。每个诊断图在331张图上的最终boxes/scores都与冻结参考逐元素相同。',
              '这些排名反映孤立ORT activation QDQ重建误差，不包括上下游误差传播、真实TRT融合或检测敏感性；也不是TensorRT Entropy内部histogram的直接导出。',
              'MinMax Engine对照已完成并仍FAIL，参见 docs/h3-minmax.md；本轮不重复该构建，不直接执行C3。', '']
    report = '\n'.join(lines)
    (OUT / 'report.md').write_text(report)
    table = []
    for row in ranking:
        table.append(f'<tr data-id="{row["tensor"]}"><td><a href="figures/{row["tensor"]}.png">{row["tensor"]}</a></td><td>{row["module"]}</td>' + ''.join(f'<td>{row[key]:.6g}</td>' if row[key] is not None else '<td>—</td>' for key in ['entropy_rel_l2', 'selected_rel_l2', 'gain', 'entropy_outside_fraction', 'development_selected_rel_l2', 'selected_R']) + '</tr>')
    unresolved = [row for row in inventory if row['onnx_value'] and row['status'] != 'confirmed_int8']
    page = '''<!doctype html><html lang="zh"><meta charset="utf-8"><title>RTMDet 全网络 Range Audit</title>
<style>body{font:16px system-ui;max-width:1450px;margin:24px auto;padding:12px}table{border-collapse:collapse;width:100%}td,th{padding:6px;border:1px solid #ccc}th{cursor:pointer;background:#e7edf5;position:sticky;top:0}img{max-width:100%}input,select{padding:8px;margin:8px}</style>
<h1>H3.2-C2：全网络 Range Audit / MSE-selected Scale</h1>'''
    page += f'<p>{len(data)} 个边界，285 calibration 选参、46 development 验证。未构建Engine。ONNX状态：{logical}。</p>'
    page += '<p>曲线为直方图近似，叉号为完整元素精确复核。MSE-selected仅指精确复核候选中calibration SSE最小；并非连续全局最优。排序不是检测敏感层排名。</p><img src="figures/rankings.png">'
    page += '<p>点击表头排序；点击Tensor查看分布/range/通道图。</p><input id="filter" placeholder="筛选 Tensor 或模块"><table id="ranking"><thead><tr><th>Tensor</th><th>模块</th><th>Entropy RelL2</th><th>MSE RelL2</th><th>改善倍数</th><th>Entropy超界率</th><th>Dev MSE RelL2</th><th>MSE R</th></tr></thead><tbody>' + ''.join(table) + '</tbody></table>'
    page += '<details><summary>非INT8 / 未解析的ONNX Tensor</summary><pre>' + html.escape(json.dumps(unresolved, ensure_ascii=False, indent=2)) + '</pre></details>'
    page += '''<script>const body=document.querySelector('#ranking tbody');document.querySelector('#filter').oninput=e=>{for(const r of body.rows)r.hidden=!r.textContent.toLowerCase().includes(e.target.value.toLowerCase());};document.querySelectorAll('#ranking th').forEach((h,i)=>h.onclick=()=>{const rows=[...body.rows];const direction=h.dataset.direction==='asc'?-1:1;h.dataset.direction=direction===1?'asc':'desc';rows.sort((a,b)=>direction*(i<2?a.cells[i].textContent.localeCompare(b.cells[i].textContent,undefined,{numeric:true}):Number(a.cells[i].textContent)-Number(b.cells[i].textContent)));rows.forEach(r=>body.appendChild(r));});</script></html>'''
    (OUT / 'index.html').write_text(page)
    write_json(OUT / 'report-complete.json', {'summary_sha256': digest(ROOT / 'benchmarks/h3-network-range-audit.json'),
               'files': {str(p.relative_to(OUT)): digest(p) for folder in ['figures', 'rankings'] for p in (OUT / folder).iterdir()},
               'report_sha256': digest(OUT / 'report.md'), 'html_sha256': digest(OUT / 'index.html')})
    print(json.dumps({key: value for key, value in summary.items() if key not in ['rankings', 'oracle_summary']}, indent=2))


if __name__ == '__main__':
    main()
