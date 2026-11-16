# 编排公共C++构建与两条输入路径；锁定来源并记录全部产物哈希，失败不伪造完成记录。
import subprocess
from pathlib import Path
from detector_reference import ROOT, digest, write_json


def main():
    output = ROOT / 'validation/h1-h2'
    output.mkdir(exist_ok=False)
    executable = ROOT.parent / 'build-shared/tensorrt-rtmdet-hand/rtmdet_offline'
    model = ROOT / 'models/rtmdet_hand_pre_nms.onnx'
    cases = ROOT / 'validation/h0/cases.json'
    locked = [executable, model, cases, ROOT / 'configs/rtmdet_hand_reference.json',
              ROOT / 'scripts/detector_reference.py', ROOT / 'models/rtmdet_hand.onnx']
    import json
    contract = json.loads((ROOT / 'configs/rtmdet_hand_reference.json').read_text())
    assert digest(model) == contract['derived_sha256']
    assert digest(ROOT / 'models/rtmdet_hand.onnx') == contract['source_sha256']
    assert digest(ROOT / 'scripts/detector_reference.py') == contract['implementation_sha256']
    for sample in json.loads(cases.read_text())['samples']:
        locked += [Path(sample['image']), Path(sample['tensor'])]
    identity = {str(p): digest(p) for p in locked}
    write_json(output / 'input-lock.json', identity)
    for precision in ['fp32', 'fp16']:
        engine = ROOT / f'engines/rtmdet_hand_{precision}.engine'
        inspector = output / (precision + '-layers.json')
        with (output / (precision + '-build.log')).open('w') as log:
            subprocess.run([str(executable), 'build', str(model), str(engine), precision, str(inspector)],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        print('Built', precision, flush=True)
        for mode in ['tensor', 'image']:
            with (output / f'{precision}-{mode}.log').open('w') as log:
                subprocess.run([str(executable), 'run', str(engine), str(cases), mode, str(output / f'{precision}-{mode}')],
                               stdout=log, stderr=subprocess.STDOUT, check=True)
        assert all(digest(Path(p)) == sha for p, sha in identity.items())
        write_json(output / f'{precision}-complete.json', {
            'engine_sha256': digest(engine), 'input_lock_sha256': digest(output / 'input-lock.json'),
            'workspace_bytes': 2147483648, 'tf32': False, 'fp16': precision == 'fp16',
            'outputs_sha256': {str(p.relative_to(output)): digest(p) for p in output.rglob('*')
                               if p.is_file() and p.name.startswith(precision) or p.is_file() and p.parent.name.startswith(precision + '-')}
        })
    print('Both engines and 46-image dual paths complete', flush=True)


if __name__ == '__main__':
    main()
