# 汇总 trtexec 各轮吞吐及延迟分位数，保留离群样本。
import re
from statistics import median
import numpy as np

import sys
from benchmark_h4 import DEST
if '--spin' in sys.argv:
    DEST = DEST.parent / 'spin'
from detector_reference import ROOT, digest, write_json
from run_range_intervention import verify
from run_selective_fp16 import read
from validate_int8 import verify_hashes

verify_hashes(
    DEST,
    read(DEST / 'complete.json')
)
manifest = read(DEST / 'manifest.json')
verify(manifest['sources'])
results = {}
for run in manifest['runs']:
    label = run['label']
    log = (DEST / (label + '.log')).read_text()
    assert '&&&& PASSED' in log
    samples = read(DEST / (label + '.json'))
    throughput = re.search(
        r'Throughput: ([\d.]+) qps',
        log
    )
    row = {'sample': run['sample'], 'count': len(samples), 'qps': float(throughput[1]),
           'unstable': 'GPU compute time is unstable' in log}
    for key in ['computeMs', 'latencyMs']:
        row[key] = np.percentile(
            [item[key] for item in samples],
            [50, 95, 99, 100]
        ).tolist()
    results.setdefault(
        run['mode'],
        []
    ).append(row)
for name, rows in results.items():
    assert len(rows) == 3
    print(
        name,
        [round(row['qps']) for row in rows],
        [round(
            median(row['latencyMs'][i] for row in rows),
            3
        ) for i in range(3)],
        sum(row['unstable'] for row in rows)
    )
write_json(
    ROOT / 'benchmarks' / ('h4-' + DEST.name + '.json'),
    {'runs': results, 'percentiles': [50, 95, 99, 100], 'manifest': manifest,
     'complete_sha256': digest(DEST / 'complete.json')}
)
