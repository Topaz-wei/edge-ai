"""H4.3 在原图坐标比较固定 Pose 的关键点稳定性，并生成本地骨架对照图。"""
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from run_h4_pose import ENGINE, MANIFEST, OUT, ROOT, MODES, digest, read, verify, verify_hashes, write_json

RAW = OUT / 'raw'
TIPS = [4, 8, 12, 16, 20]


def load():
    verify(read(OUT / 'input-lock.json'))
    rows = read(MANIFEST)['samples']
    meta = read(RAW / 'complete.json')
    if (meta['cases_sha256'] != digest(MANIFEST) or meta['engine_sha256'] != digest(ENGINE)
            or meta['mode'] != 'image' or meta['samples'] != len(rows)):
        raise ValueError('Pose identity mismatch')
    files = {item['path']: item['sha256'] for item in meta['files']}
    verify_hashes(
        RAW,
        files
    )
    groups = {}
    for index, row in enumerate(rows):
        name = f'b1_{index}_decoded.bin'
        if name not in files:
            raise ValueError(name)
        points = np.fromfile(
            RAW / name,
            dtype=np.float64
        ).reshape((21, 6))
        if not np.isfinite(points).all() or not np.all(points[:, 5] == 1) or np.any(points[:, 4] <= 0):
            raise ValueError(row['id'])
        group = groups.setdefault(
            row['target'],
            {}
        )
        group[row['mode']] = {**row, 'xy': points[:, 2:4], 'score': points[:, 4]}
    return groups


def stats(values):
    return {'mean': float(np.mean(values)), 'median': float(np.median(values)),
            'p95': float(np.percentile(
                values,
                95
            )), 'max': float(np.max(values))}


def compare(
    groups,
    keys,
    mode,
    ref
):
    rows = {}
    for key in sorted(keys):
        group = groups[key]
        x, y, r, b = group['manual']['bbox']
        scale = max(
            r - x,
            b - y
        )
        delta = np.linalg.norm(
            group[mode]['xy'] - group[ref]['xy'],
            axis=1
        )
        # 共同命中时统一按三组预测筛选画内点，不能据此判断遮挡。
        relevant = MODES if ref == 'fp16' else [mode, ref]
        inside = np.ones(
            21,
            dtype=bool
        )
        for name in relevant:
            xy = group[name]['xy']
            inside &= ((xy >= 0) & (xy < [360, 640])).all(axis=1)
        rows[key] = {'inside': inside.tolist(), 'px': delta.tolist(), 'mean_px': float(delta.mean()),
                     'max_px': float(delta.max()), 'worst_joint': int(delta.argmax()),
                     'mean_fraction': float(delta.mean() / scale),
                     'score_mae': float(np.abs(group[mode]['score'] - group[ref]['score']).mean()),
                     'detection_score': group[mode]['detection_score'],
                     'mean_pose_score': float(group[mode]['score'].mean())}
    distances = np.asarray([row['px'] for row in rows.values()])
    mask = np.asarray([row['inside'] for row in rows.values()])
    return {'inside_count': int(mask.sum()), 'inside_px': stats(distances[mask]),
            'inside_hands_gt_10px': int(((distances > 10) & mask).any(axis=1).sum()),
            'hands': len(rows), 'points_px': stats(distances), 'tips_px': stats(distances[:, TIPS]),
            'hand_means_px': stats(distances.mean(axis=1)),
            'hand_means_fraction': stats([row['mean_fraction'] for row in rows.values()]),
            'hands_max_gt_10px': int((distances.max(axis=1) > 10).sum()), 'rows': rows}


def plot(
    group,
    path
):
    # 四列共用人工框中心和显示范围，实际推理各用自己的框。
    manual = group['manual']
    image = cv2.imread(manual['image'])[:, :, ::-1]
    x, y, r, b = manual['bbox']
    radius = .82 * max(
        r - x,
        b - y
    )
    cx, cy = (x + r) / 2, (y + b) / 2
    fig, axes = plt.subplots(
        1,
        4,
        figsize=(12, 3.36)
    )
    for ax, mode, label in zip(
        axes,
        ['manual'] + MODES,
        ['Manual ROI', 'FP16', 'P0', 'E1']
    ):
        ax.imshow(image)
        ax.set_xlim(
            cx - radius,
            cx + radius
        )
        ax.set_ylim(
            cy + radius,
            cy - radius
        )
        ax.axis('off')
        if mode not in group:
            ax.set_title(label + ' / no match')
            continue
        data = group[mode]
        a, t, c, d = data['bbox']
        ax.plot(
            [a, c, c, a, a],
            [t, t, d, d, t],
            color='white',
            lw=.8,
            ls='--'
        )
        for i, color in enumerate(['#ff5656', '#ffcf40', '#40ff87', '#42eaff', '#cb8fff']):
            start = 1 + i * 4
            chain = data['xy'][[0] + list(range(
                start,
                start + 4
            ))]
            ax.plot(
                *chain.T,
                color=color,
                lw=1.4,
                marker='o',
                markersize=3
            )
        ax.set_title(f"{label} / {data['score'].mean():.3f}")
    fig.tight_layout(pad=.3)
    fig.savefig(
        path,
        dpi=110
    )
    plt.close(fig)


def main():
    groups = load()
    baseline = {k for k, g in groups.items() if 'fp16' in g}
    results = {}
    for mode in MODES:
        hits = {k for k, g in groups.items() if mode in g}
        if not baseline <= hits or len(baseline) != 55:
            raise ValueError(mode)
        row = {'common_vs_manual': compare(
            groups,
            baseline,
            mode,
            'manual'
        )}
        if mode != 'fp16':
            row['common_vs_fp16'] = compare(
                groups,
                baseline,
                mode,
                'fp16'
            )
            row['added_vs_manual'] = compare(
                groups,
                hits - baseline,
                mode,
                'manual'
            )
        results[mode] = row
    report = {'engine_sha256': digest(ENGINE), 'input_lock_sha256': digest(OUT / 'input-lock.json'),
              'complete_sha256': digest(RAW / 'complete.json'), 'analysis_sha256': digest(Path(__file__)),
              'validation_used': False, 'results': results}
    write_json(
        ROOT / 'benchmarks/h4-pose.json',
        report
    )
    gallery = OUT / 'review'
    gallery.mkdir(exist_ok=True)
    html = ['<!doctype html><meta charset="utf-8"><title>H4.3 驾驶员手部姿态</title>',
            '<style>body{max-width:1250px;margin:auto;font:16px sans-serif}img{width:100%}</style>',
            '<h1>H4.3 驾驶员手部姿态</h1><p>左列使用人工手框。全部骨架均为预测，标题数值为 21 点平均分。白虚线为送入裁剪的框。无匹配时显示原图局部。</p>']
    added = sorted(results['e1']['added_vs_manual']['rows'])
    def worst(key):
        return max(results[m]['common_vs_fp16']['rows'][key]['max_px'] for m in MODES[1:])
    for key in added + sorted(
        baseline,
        key=lambda k: (-worst(k), k)
    ):
        filename = key.replace(
            '/',
            '_'
        ) + '.png'
        plot(
            groups[key],
            gallery / filename
        )
        title = '新增命中' if key in added else f'相对 FP16 最大位移 {worst(key):.2f} px'
        html.append(f'<h3>{key} · {title}</h3><img loading="lazy" src="{filename}" alt="{key}">')
    (gallery / 'index.html').write_text('\n'.join(html))


if __name__ == '__main__':
    main()
