# 汇总Inspector可见张量格式；混合层不能据此断言内部每项算术精度。
import json
from collections import Counter
from detector_reference import ROOT, digest, write_json


def main():
    result = {}
    for precision in ['fp32', 'fp16']:
        path = ROOT / f'validation/h1-h2/{precision}-layers.json'
        layers = json.loads(path.read_text())['Layers']
        counts = Counter()
        details = []
        for layer in layers:
            formats = [tensor.get('Format/Datatype', '') for tensor in layer.get('Inputs', []) + layer.get('Outputs', [])]
            has_half = any('FP16' in value or 'Half' in value for value in formats)
            has_float = any('FP32' in value or 'Float' in value for value in formats)
            category = 'mixed_fp16_fp32' if has_half and has_float else 'fp16' if has_half else 'fp32' if has_float else 'other'
            counts[category] += 1
            details.append({'name': layer['Name'], 'visible_io_precision': category})
        log = ROOT / f'validation/h1-h2/{precision}-build.log'
        warnings = [line for line in log.read_text().splitlines()
                    if any(word in line.lower() for word in ['subnormal', 'overflow', 'nan', 'warning', 'not natively support int64'])]
        result[precision] = {'layers': len(layers), 'visible_io_formats': dict(counts), 'per_layer': details,
                             'inspector_sha256': digest(path), 'build_log_sha256': digest(log), 'warnings': warnings}
    result['interpretation'] = 'Counts classify Inspector input/output tensor formats; not proof of internal accumulation precision.'
    write_json(ROOT / 'benchmarks/layer-precision.json', result)
    print(json.dumps({key: {'layers': value['layers'], 'formats': value['visible_io_formats'], 'warnings': value['warnings']}
                      for key, value in result.items() if key != 'interpretation'}, indent=2))


if __name__ == '__main__':
    main()
