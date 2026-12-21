"""按帧序号对齐摄像头、NVTX、CUDA 调用与内核区间，检查 USB 解绑附近的慢帧。"""
from bisect import bisect_left
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys

from analyze_h55 import duration, ranges
from analyze_h5107 import check_row, enrich, read_csv, statistics, WARMUP
from analyze_h5108 import disconnects
from trace_h5108 import FRAMES, MODE, verify


def summarize(root):
    prefix = root / "trace"
    verify(
        prefix,
        MODE
    )
    notices = disconnects(root / "usb.csv")
    rows = read_csv(prefix.with_suffix(".csv"))
    uri = prefix.with_suffix(".sqlite").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(
        uri,
        uri=True
    )) as db:
        scenes = ranges(
            db,
            "Scene Branches"
        )
        waits = ranges(
            db,
            "Wait Count Ready"
        )
        copies = db.execute("""
            SELECT r.start,m.end,r.globalTid
            FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN CUPTI_ACTIVITY_KIND_MEMCPY m
            ON r.correlationId=m.correlationId
            WHERE m.bytes=4 AND m.copyKind=2 ORDER BY r.start
        """).fetchall()
        if len(waits) != FRAMES or len(copies) != FRAMES:
            raise ValueError("Missing YOLO count records")
        if len(scenes) != FRAMES or len(rows) != FRAMES:
            raise ValueError("Incomplete trace")
        kernels = db.execute("SELECT start,end FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start").fetchall()
        calls = db.execute("""
            SELECT r.start,r.end,s.value FROM CUPTI_ACTIVITY_KIND_RUNTIME r
            JOIN StringIds s ON s.id=r.nameId ORDER BY r.start
        """).fetchall()
    starts = [k[0] for k in kernels]
    api = [r[0] for r in calls]
    details = []
    for i in range(WARMUP, FRAMES):
        row = rows[i]
        check_row(
            row,
            i + 1,
            False
        )
        enrich(
            rows[i - 1],
            row
        )
        start, end, _ = scenes[i]
        submit, copied, thread = copies[i]
        waiting, ready, owner = waits[i]
        if thread != owner or not start <= submit <= waiting <= ready <= end:
            raise ValueError("YOLO count alignment failed")
        spans = kernels[bisect_left(starts, start):bisect_left(starts, end)]
        operations = calls[bisect_left(api, start):bisect_left(api, end)]
        if not spans or sum(name.startswith("cudaGraphLaunch") for _, _, name in operations) != 2:
            raise ValueError(f"Missing CUDA activity at {i + 1}")
        a, b, name = max(
            operations,
            key=lambda op: op[1] - op[0]
        )
        offset = min(
            (row["completed_s"] - t for t in notices),
            key=abs
        )
        details.append({
            "frame": i + 1,
            "offset_ms": 1000 * offset,
            "interval_ms": row["interval_ms"],
            "pipeline_ms": row["pipeline_ms"],
            "acquire_ms": row["acquire_ms"],
            "branch_ms": (end - start) / 1e6,
            "count_wait_ms": (ready - waiting) / 1e6,
            "copy_to_return_ms": (ready - copied) / 1e6,
            "kernel_union_ms": duration(spans) / 1e6,
            "max_kernel_ms": max(y - x for x, y in spans) / 1e6,
            "api_ms": (b - a) / 1e6,
            "api": name
        })
    return {
        "tails": [r for r in details if r["interval_ms"] > 50],
        "stats": {
            name: statistics(r[name] for r in details)
            for name in ("branch_ms", "kernel_union_ms", "max_kernel_ms", "api_ms", "count_wait_ms", "copy_to_return_ms")
        }
    }


if __name__ == "__main__":
    print(json.dumps(
        summarize(Path(sys.argv[1])),
        indent=2
    ))
