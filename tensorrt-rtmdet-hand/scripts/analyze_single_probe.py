# 单点Pilot同时报告中间误差与同精度末端扰动；不同诊断图之间不计算局部误差差分。
import json
import os
import re
from collections import Counter
from pathlib import Path
import numpy as np
os.environ.setdefault('MPLCONFIGDIR', '/tmp/rtmdet-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from detector_reference import ROOT, digest, write_json, postprocess
from single_probe import OUT, POINTS, check_lock, resume
from capture_activation_probe import raw_checked
from activation_metrics import metrics
from analyze_activation_probe import summarize, plot_value
from analyze_int8_branches import verify_sources
from validate_int8 import load_raw, layer_category
from validate_stages import match


def original_folder(mode):
    if mode == 'int8':
        return ROOT/'validation/h3-int8/tensor'
    return ROOT/'validation/h1-h2'/(mode+'-tensor')


def inspector_info(path):
    layers = json.loads(path.read_text())['Layers']
    early = []
    for layer in layers:
        if re.search(r'(?<![A-Za-z0-9_])(Conv_0|Sigmoid_1|Mul_2)(?![0-9])',layer['Name']):
            early.append({'name':layer['Name'],'type':layer.get('LayerType'),
                          'inputs':layer.get('Inputs',[]),'outputs':layer.get('Outputs',[])})
    counts = Counter(layer_category([v.get('Format/Datatype','') for v in l.get('Inputs',[])+l.get('Outputs',[])]) for l in layers)
    return {'sha256':digest(path),'layer_count':len(layers),'visible_io_formats':dict(counts),'first_conv_activation_layers':early}


def analyze_point(name):
    folder = OUT/name
    markers = ['ort-complete.json'] + [m+'-'+s+'-complete.json' for m in ['fp32','fp16','int8'] for s in ['build','pilot']]
    for marker in markers:
        if not resume(folder/marker):
            raise ValueError('Incomplete point: '+name+' '+marker)
    config = json.loads((folder/'pilot.json').read_text())
    records = []
    for sample in config['samples']:
        ort = {o['name']: raw_checked(folder/'ort',sample,o) for o in config['outputs']}
        gold_dets = postprocess(ort['1442'],ort['1415'],sample['ratio'])
        for mode in ['fp32','fp16','int8']:
            actual = {o['name']:raw_checked(folder/(mode+'-pilot'),sample,o) for o in config['outputs']}
            old_boxes,old_scores = load_raw(original_folder(mode),sample['id'])
            old_dets = postprocess(old_boxes,old_scores,sample['ratio'])
            new_dets = postprocess(actual['1442'],actual['1415'],sample['ratio'])
            records.append({'sample':sample['id'],'mode':mode,
                'activation_vs_ort':metrics(ort[name],actual[name]),
                'bbox_vs_original':metrics(old_boxes.reshape(1,2100,4),actual['1442']),
                'score_vs_original':metrics(old_scores.reshape(1,2100,1),actual['1415']),
                'detections_vs_original':match(old_dets,new_dets,max(sample['width'],sample['height'])),
                'detections_vs_ort':match(gold_dets,new_dets,max(sample['width'],sample['height']))})
    summary = {}
    inspectors = {}
    for mode in ['fp32','fp16','int8']:
        rows = [r for r in records if r['mode']==mode]
        stat = {}
        for comparison in ['activation_vs_ort','bbox_vs_original','score_vs_original']:
            keys = ['mae','rmse','max_abs','relative_l2','cosine','reference_min','reference_max','reference_mean','reference_std',
                    'actual_min','actual_max','actual_mean','actual_std']
            stat[comparison] = {key:summarize([r[comparison][key] for r in rows]) for key in keys}
        for comparison in ['detections_vs_original','detections_vs_ort']:
            stat[comparison] = {k:sum(r[comparison][k] for r in rows) for k in ['reference_count','actual_count','missing','extra']}
        summary[mode] = stat
        original_inspector = (ROOT/'engines/rtmdet_hand_int8_fp16.engine.layers.json' if mode=='int8'
                              else ROOT/'validation/h1-h2'/(mode+'-layers.json'))
        inspectors[mode] = {'original':inspector_info(original_inspector),
                            'diagnostic':inspector_info(Path(str(folder/(mode+'.engine'))+'.layers.json'))}
    return {'point':name,'pilot_count':8,'records':records,'summary':summary,'inspectors':inspectors,
            'completion_sha256':{m:digest(folder/m) for m in markers}}


def main():
    baseline = verify_sources()
    check_lock()
    results = [analyze_point(n) for n in POINTS]
    # 相同8图比较752单点与H3.1-B粗观测，不能把该比较视为原engine内部真值。
    from capture_activation_probe import resumed as coarse_verified
    coarse = ROOT/'validation/h3-activation'
    config = json.loads((OUT/'752/pilot.json').read_text())
    coarse_comparison = {}
    for mode in ['fp32','fp16','int8']:
        marker = coarse/(mode+'-full-complete.json')
        if not coarse_verified(marker):
            raise ValueError('Incomplete coarse probe baseline')
        errors = []
        for sample in config['samples']:
            single = raw_checked(OUT/'752'/(mode+'-pilot'),sample,config['outputs'][-1])
            previous = np.fromfile(coarse/(mode+'-full')/(sample['id']+'_backbone_stage1.bin'),dtype=np.float32).reshape(single.shape)
            errors.append({'sample':sample['id'],'metrics':metrics(previous,single)})
        coarse_comparison[mode] = {'completion_sha256':digest(marker),'samples':errors,
                                   'max_abs':max(r['metrics']['max_abs'] for r in errors)}
    report = {'single_752_vs_coarse':coarse_comparison, 'points':results,'baseline_identities':baseline,'input_lock_sha256':digest(OUT/'input-lock.json'),
              'analysis_sha256':digest(Path(__file__)),'metrics_sha256':digest(ROOT/'scripts/activation_metrics.py'),
              'formal_threshold':.3,'validation_used':False,'expanded_to_46':False,
              'interpretation':'Intermediate errors belong to diagnostic engines. Small final drift does not prove identical internal execution. Do not subtract metrics across probes.'}
    report_path = ROOT/'benchmarks/h3-single-probes.json'
    write_json(report_path,report)
    review = OUT/'review'
    review.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    for mode in ['fp32','fp16','int8']:
        axes[0].plot(list(POINTS),[plot_value(r['summary'][mode]['activation_vs_ort']['relative_l2']) for r in results],marker='o',label=mode)
        axes[1].plot(list(POINTS),[plot_value(r['summary'][mode]['activation_vs_ort']['cosine']) for r in results],marker='o',label=mode)
    axes[0].set_yscale('symlog',linthresh=1e-5)
    axes[0].set_ylabel('Relative L2 median vs ORT')
    axes[1].set_ylabel('Cosine median vs ORT')
    for ax in axes:
        ax.set_xlabel('Independent diagnostic engine probe')
        ax.legend()
        ax.grid(alpha=.2)
    fig.suptitle('8 development images — independent single probes, not local error increments')
    fig.savefig(review/'pilot.png',dpi=150)
    plt.close(fig)
    html = '''<!doctype html><meta charset="utf-8"><title>H3.1-C 单点Pilot</title>
<style>body{font:16px system-ui;margin:24px}table{border-collapse:collapse}td,th{border-bottom:1px solid #ddd;padding:8px}img{max-width:100%}pre{white-space:pre-wrap}</style>
<h1>H3.1-C：中间误差与最终观测扰动</h1><p>1521、702、752分别来自独立诊断ONNX，各8图、三种TRT精度。正式阈值0.3。不得将不同点误差相减解释为局部算子误差。</p>
<p>本轮三个INT8单点的最终raw输出均有明显扰动，不能仅凭检测数仍为0判断无扰动。1521/702拆开首层融合；752复现Stage 1失真，但仍是诊断图证据。本轮停留在8图Pilot，不自动扩展46图。</p><p><a href="../../../benchmarks/h3-single-probes.json">完整逐图指标与Inspector融合对照JSON</a></p><img src="pilot.png">'''
    for point in results:
        html += '<h2>Tensor '+point['point']+'</h2><table><tr><th>精度</th><th>中间RelL2中位 / Cosine中位</th><th>末端Bbox MAE中位 / RMSE中位 / MaxAbs最坏</th><th>末端Score MAE中位 / RMSE中位 / MaxAbs最坏</th><th>同精度原始→诊断框数 / missing / extra</th></tr>'
        for mode,s in point['summary'].items():
            a=s['activation_vs_ort'];b=s['bbox_vs_original'];c=s['score_vs_original'];d=s['detections_vs_original']
            html+=f'<tr><td>{mode}</td><td>{a["relative_l2"].get("median")} / {a["cosine"].get("median")}</td><td>{b["mae"]["median"]:.6g} / {b["rmse"]["median"]:.6g} / {b["max_abs"]["max"]:.6g}</td><td>{c["mae"]["median"]:.6g} / {c["rmse"]["median"]:.6g} / {c["max_abs"]["max"]:.6g}</td><td>{d["reference_count"]}→{d["actual_count"]} / {d["missing"]} / {d["extra"]}</td></tr>'
        html+='</table><details><summary>首层卷积/激活融合对照</summary><pre>'+json.dumps(point['inspectors'],ensure_ascii=False,indent=2)+'</pre></details>'
    (review/'index.html').write_text(html)
    write_json(OUT/'analysis-complete.json',{'report_sha256':digest(report_path),'files':{str(p):digest(p) for p in review.glob('*')}})
    for point in results:
        print(point['point'],json.dumps(point['summary']['int8'],indent=2),flush=True)


if __name__ == '__main__':
    main()
