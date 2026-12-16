# H4 共用的历史 Engine 与开发输出清单，核对构建身份。
from detector_reference import ROOT, digest
from run_selective_fp16 import read

OUT = ROOT / 'experiments/h4'
FOLDERS = {'fp16': ROOT / 'validation/h1-h2'}
for experiment, modes in [
    ('h3_stage_int8', 'g0 g1 g2 g3'),
    ('h3_2_d_range_intervention', 'd2'),
    ('h3_local_fp16', 'f3'),
    ('h3_selective_fp16', 'stem_stage1 backbone'),
    ('h3_combined_fp16', 'e1 e2')
]:
    for mode in modes.split():
        FOLDERS[mode] = ROOT / 'experiments' / experiment / mode


def engine(mode):
    folder = FOLDERS[mode]
    if mode == 'fp16':
        path = ROOT / 'engines/rtmdet_hand_fp16.engine'
        meta = read(folder / 'fp16-complete.json')
    else:
        path = folder / 'model.engine'
        meta = read(folder / 'build-meta.json')
    if digest(path) != meta['engine_sha256']:
        raise ValueError('Engine identity mismatch: ' + mode)
    return path
