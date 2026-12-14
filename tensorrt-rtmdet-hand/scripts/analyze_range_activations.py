# 对全量参考激活做精确分位数、通道范围和cache包络对照；图表不冒充真实INT8执行分布。
import json
import os
import sys
from pathlib import Path
import numpy as np
os.environ.setdefault('MPLCONFIGDIR','/tmp/rtmdet-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from detector_reference import ROOT,digest,write_json
from capture_range_activations import OUT,POINTS,verify_lock
from range_metrics import decode_scale,range_counts
from analyze_int8_branches import verify_sources

QUANTILES=[0.1,1,50,99,99.9]


def statistics(a,scale,edges,abs_edges):
    if a.ndim!=4:
        raise ValueError('Expected NCHW')
    count=a.size
    channel_min=np.full(a.shape[1],np.inf)
    channel_max=np.full(a.shape[1],-np.inf)
    channel_out=np.zeros(a.shape[1],dtype=np.int64)
    hist=np.zeros(len(edges)-1,dtype=np.int64)
    abs_hist=np.zeros(len(abs_edges)-1,dtype=np.int64)
    total=total_square=error_square=error_abs=0.
    outside_symmetric=outside_grid=zeros=0
    per_image=[]
    for image in a:
        x=image.astype(np.float64)
        if not np.isfinite(x).all():
            raise ValueError('Nonfinite reference activation')
        channel_min=np.minimum(channel_min,x.min(axis=(1,2)))
        channel_max=np.maximum(channel_max,x.max(axis=(1,2)))
        total+=float(x.sum())
        total_square+=float(np.square(x).sum())
        zeros+=int(np.count_nonzero(x==0))
        hist+=np.histogram(x,bins=edges)[0]
        abs_hist+=np.histogram(np.abs(x),bins=abs_edges)[0]
        row={'min':float(x.min()),'max':float(x.max())}
        if scale is not None:
            c=range_counts(x,scale)
            outside_symmetric+=c['outside_symmetric']
            outside_grid+=c['outside_grid']
            channel_out+=np.count_nonzero((x < -128*scale)|(x > 127*scale),axis=(1,2))
            quantized=np.rint(np.clip(x/scale,-128,127))*scale
            error=quantized-x
            error_square+=float(np.square(error).sum())
            error_abs+=float(np.abs(error).sum())
            row['reference_outside_grid_fraction']=c['outside_grid']/x.size
        per_image.append(row)
    # 一次只对一个Tensor做精确分位数；不修改mmap，避免破坏后续逐通道身份。
    q=np.percentile(a,QUANTILES)
    abs_q=np.percentile(np.abs(a),QUANTILES)
    mean=total/count
    result={'samples':a.shape[0],'elements':count,'min':float(channel_min.min()),'max':float(channel_max.max()),
            'mean':mean,'std':float(np.sqrt(max(0,total_square/count-mean*mean))),
            'percentiles':dict(zip(map(str,QUANTILES),map(float,q))),
            'abs_percentiles':dict(zip(map(str,QUANTILES),map(float,abs_q))),
            'zero_fraction':zeros/count,'channel_min':channel_min.tolist(),'channel_max':channel_max.tolist(),
            'signed_histogram':{'edges':edges.tolist(),'counts':hist.tolist()},
            'absolute_histogram':{'edges':abs_edges.tolist(),'counts':abs_hist.tolist()},'per_image':per_image}
    if hist.sum()!=count or abs_hist.sum()!=count:
        raise ValueError('Histogram lost elements')
    if scale is not None:
        result.update({'reference_outside_symmetric_fraction':outside_symmetric/count,
                       'reference_outside_grid_fraction':outside_grid/count,
                       'per_channel_outside_grid_fraction':(channel_out/(a.shape[0]*a.shape[2]*a.shape[3])).tolist(),
                       'isolated_qdq_mae':error_abs/count,'isolated_qdq_rmse':float(np.sqrt(error_square/count)),
                       'isolated_qdq_relative_l2':float(np.sqrt(error_square/total_square)) if total_square else None})
    return result


def plot_tensor(name,row,folder):
    fig,axes=plt.subplots(2,2,figsize=(13,8),constrained_layout=True)
    for split,color in [('calibration','#1671c5'),('development','#e78313')]:
        s=row[split]
        for ax,key in [(axes[0,0],'signed_histogram'),(axes[0,1],'absolute_histogram')]:
            h=s[key];e=np.asarray(h['edges']);centers=(e[:-1]+e[1:])/2
            ax.step(centers,np.asarray(h['counts'])/s['elements'],where='mid',label=split,color=color)
        channels=np.arange(len(s['channel_min']))
        axes[1,0].plot(channels,s['channel_min'],color=color,linestyle='--',label=split+' min')
        axes[1,0].plot(channels,s['channel_max'],color=color,label=split+' max')
        if 'per_channel_outside_grid_fraction' in s:
            axes[1,1].plot(channels,100*np.asarray(s['per_channel_outside_grid_fraction']),color=color,label=split)
    scale=row['scale']
    if scale is not None:
        for x in [-128*scale,127*scale]:
            axes[0,0].axvline(x,color='crimson',linestyle=':',label='cache grid bound' if x>0 else None)
            axes[1,0].axhline(x,color='crimson',linestyle=':')
        axes[0,1].axvline(127*scale,color='crimson',linestyle=':',label='127 * scale')
    axes[0,0].set(title='Signed reference activations / cache grid',xlabel='Activation',ylabel='Probability per bin')
    axes[0,1].set(title='Absolute reference activation distribution',xlabel='Absolute activation',ylabel='Probability per bin')
    axes[0,0].set_yscale('log')
    axes[0,1].set_xscale('symlog',linthresh=1e-6)
    axes[0,1].set_yscale('log')
    axes[1,0].set(title='Per-channel full min/max',xlabel='Channel index',ylabel='Activation')
    axes[1,1].set(title='Reference outside cache grid (not TRT clipping)',xlabel='Channel index',ylabel='Percent of reference elements')
    for ax in axes.flat:
        ax.legend()
        ax.grid(alpha=.2)
    fig.suptitle('Tensor '+name+' | '+row['label']+' | ORT FP32; calibration=285 / development=46')
    fig.savefig(folder/(name+'.png'),dpi=140)
    plt.close(fig)


LABELS=['Input BGR normalized','Stem Conv0 pre-activation','Stem SiLU 1','Stem SiLU 2','Stem output',
        'Stage1 depthwise downsample','Stage1 branch input','Stage1 main branch','Stage1 inner pointwise',
        'Stage1 residual add','Stage1 concat','Stage1 attention gate','Stage1 gated features','Stage1 output',
        'Stage2 output','Stage3 output','Stage4 output','Shared head S8','Shared head S16','Shared head S32']


def main():
    baseline=verify_sources()
    verify_lock()
    captures={}
    for split in ['calibration','development']:
        marker=OUT/(split+'-complete.json')
        record=json.loads(marker.read_text())
        if record['input_lock_sha256']!=digest(OUT/'input-lock.json'):
            raise ValueError('Capture input lock mismatch')
        for p,h in record['files'].items():
            if digest(Path(p))!=h:
                raise ValueError('Activation data changed')
        captures[split]=digest(marker)
    cache=ROOT/'validation/h3-int8/rtmdet_hand_int8.cache'
    cache_lines=cache.read_text().splitlines()
    if cache_lines[0]!='TRT-8502-EntropyCalibration2':
        raise ValueError('Unexpected cache version')
    scales={}
    for line in cache_lines[1:]:
        name,hex_value=line.rsplit(': ',1)
        scales[name]=(decode_scale(hex_value),hex_value)
    layers=json.loads((ROOT/'engines/rtmdet_hand_int8_fp16.engine.layers.json').read_text())['Layers']
    config=json.loads((OUT/'config.json').read_text())
    review=OUT/'review';review.mkdir(exist_ok=True)
    results=[]
    action=sys.argv[1] if len(sys.argv)>1 else 'all'
    for name,label in zip(POINTS,LABELS):
        if action not in ['all','report',name]:
            continue
        if action=='report':
            row=json.loads((OUT/(name+'-stats.json')).read_text())
            marker=json.loads((OUT/(name+'-stats-complete.json')).read_text())
            if marker['script_sha256']!=digest(Path(__file__)) or marker['capture_sha256']!=captures:
                raise ValueError('Stale per-tensor statistics')
            for p,h in marker['files'].items():
                if digest(Path(p))!=h:
                    raise ValueError('Statistics changed')
            results.append(row)
            continue
        arrays={s:np.load(OUT/s/(name+'.npy'),mmap_mode='r') for s in ['calibration','development']}
        scale,hex_value=scales.get(name,(None,None))
        low=min(float(a.min()) for a in arrays.values());high=max(float(a.max()) for a in arrays.values())
        edges=np.linspace(min(low,-128*scale if scale else low),max(high,127*scale if scale else high),401)
        if edges[0]==edges[-1]:
            edges=np.linspace(edges[0]-1,edges[-1]+1,401)
        limit=max(abs(low),abs(high),127*scale if scale else 0,1e-6)
        abs_edges=np.concatenate(([0.],np.geomspace(1e-8,limit*(1+1e-7),400)))
        related=[l for l in layers if any(v.get('Name')==name for v in l.get('Inputs',[])+l.get('Outputs',[]))]
        row={'tensor':name,'label':label,'scale':scale,'cache_hex':hex_value,
             'symmetric_R':127*scale if scale else None,'grid_low':-128*scale if scale else None,
             'inspector_related_layers':related,'shape':list(arrays['calibration'].shape[1:])}
        for split,a in arrays.items():
            row[split]=statistics(a,scale,edges,abs_edges)
            row[split]['per_image_ids']=[x['sample_id'] for x in config['datasets'][split]]
        p=np.asarray(row['calibration']['signed_histogram']['counts'])/row['calibration']['elements']
        q=np.asarray(row['development']['signed_histogram']['counts'])/row['development']['elements']
        row['cal_dev_histogram_total_variation']=float(.5*np.abs(p-q).sum())
        row['development_mean_shift_in_calibration_std']=(row['development']['mean']-row['calibration']['mean'])/row['calibration']['std'] if row['calibration']['std'] else None
        results.append(row)
        write_json(OUT/(name+'-stats.json'),row)
        plot_tensor(name,row,review)
        write_json(OUT/(name+'-stats-complete.json'),{'script_sha256':digest(Path(__file__)),
                   'capture_sha256':captures,'files':{str(p):digest(p) for p in [OUT/(name+'-stats.json'),review/(name+'.png')]}})
        print(name,'cal/dev grid outside',row['calibration'].get('reference_outside_grid_fraction'),row['development'].get('reference_outside_grid_fraction'),flush=True)
    if action not in ['all','report']:
        return
    report={'tensors':results,'cache_sha256':digest(cache),'baseline_identities':baseline,'capture_sha256':captures,
            'script_sha256':digest(Path(__file__)),'metrics_sha256':digest(ROOT/'scripts/range_metrics.py'),
            'quantiles':'exact full population, numpy linear interpolation','calibration':285,'development':46,'validation_used':False,
            'interpretation':'ORT reference distribution vs cache grid; outside fractions and isolated QDQ are not observed TensorRT clipping/errors.'}
    report_path=ROOT/'benchmarks/h3-range.json';write_json(report_path,report)
    html='''<!doctype html><meta charset="utf-8"><title>RTMDet整体结构与量化范围</title>
<style>body{font:16px system-ui;margin:24px;background:#f2f5f8}section{background:white;padding:20px;margin:20px 0}table{border-collapse:collapse}td,th{padding:8px;border-bottom:1px solid #ddd}img{max-width:100%}pre{white-space:pre-wrap}.flow{background:#dcebf8;padding:20px;line-height:2}</style>
<h1>先看结构，再看Activation / Range</h1><div class="flow">BGR整图320×320 → Stem(160×160) → Stage1(80×80) → Stage2(40×40) → Stage3(20×20) → Stage4(10×10)<br>Stage2/3/4 → Neck上采样融合＋下采样回传 → 40×40 / 20×20 / 10×10三个Head入口<br>各尺度：分类logits → Sigmoid；回归距离 → 坐标解码 → 2100候选 → CPU NMS</div>
<p><a href="../../../docs/h3-range-analysis.md">整体结构与分析报告</a> · <a href="../../../benchmarks/h3-range.json">完整统计JSON</a></p>
<p>285张calibration与46张development独立统计，全量精确分位数。图中红线是cache换算范围，不是实测激活边界。范围外比例不是TRT真实clipping率；没有构建或修改任何TRT engine。</p>'''
    for r in results:
        html+='<section><h2>'+r['tensor']+' — '+r['label']+'</h2><p>scale='+str(r['scale'])+'；对称R=127s='+str(r['symmetric_R'])+'</p>'
        html+='<table><tr><th>集合</th><th>min / max</th><th>P0.1 / P1 / P50 / P99 / P99.9</th><th>mean / std</th><th>参考网格外%</th><th>孤立QDQ RelL2</th></tr>'
        for split in ['calibration','development']:
            a=r[split];qs=' / '.join(f'{a["percentiles"][str(q)]:.5g}' for q in QUANTILES)
            html+=f'<tr><td>{split}</td><td>{a["min"]:.5g} / {a["max"]:.5g}</td><td>{qs}</td><td>{a["mean"]:.5g} / {a["std"]:.5g}</td><td>{100*a.get("reference_outside_grid_fraction",0):.6g}</td><td>{a.get("isolated_qdq_relative_l2")}</td></tr>'
        html+='</table><img src="'+r['tensor']+'.png"><details><summary>原始INT8 Inspector相关层（空列表表示无精确同名可见边界）</summary><pre>'+json.dumps(r['inspector_related_layers'],ensure_ascii=False,indent=2)+'</pre></details></section>'
    (review/'index.html').write_text(html)
    write_json(OUT/'analysis-complete.json',{'report_sha256':digest(report_path),'files':{str(p):digest(p) for p in review.glob('*')}})


if __name__=='__main__':
    main()
