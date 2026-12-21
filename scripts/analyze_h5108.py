"""按单调时钟对齐 H5.10.8 裸采集、回放、现场长尾与 USB 接口解绑通知。"""
from bisect import bisect_left
import csv
import json
from pathlib import Path
import sys

from analyze_h5105 import probe_timing
from analyze_h5107 import check_row, enrich, read_csv, statistics, WARMUP
from benchmark_h5108 import COUNTS, MODE, verify


def disconnects(path):
    with path.open() as stream:
        return [
            float(r["time"]) for r in csv.DictReader(stream)
            if r["action"] == "unbind" and r["device"] == "1-4:1.0"
        ]


def frames(
    root,
    suite
):
    prefix = root / suite
    log = prefix.with_suffix(".log").read_text().splitlines()
    meta = json.loads((root / "meta.json").read_text())
    if suite == "raw":
        if "MJPG 1280x720 30 FPS buffers=2" not in log:
            raise ValueError("Wrong capture format")
        raw = read_csv(root / "probe.csv")
    else:
        if verify(
            prefix,
            MODE
        ) != meta["engines"] or f"Frames: {COUNTS[suite]}" not in log:
            raise ValueError("Invalid Graph run")
        raw = read_csv(prefix.with_suffix(".csv"))
        if suite == "camera":
            for marker in (
                "Capture FOURCC: MJPG", "Capture buffers: requested=2, actual=2",
                "Source FPS: 30; writer FPS: 30", "Actual capture: 1280x720; backend: V4L2"
            ):
                if marker not in log:
                    raise ValueError("Unexpected camera settings")
        elif "Capture FOURCC: FFV1" not in log or not any("360x640" in line for line in log):
            raise ValueError("Unexpected replay format")
    if len(raw) != COUNTS[suite]:
        raise ValueError("Truncated run")
    for i in range(WARMUP, len(raw)):
        prev, row = raw[i - 1], raw[i]
        if suite == "raw":
            row.update(probe_timing(
                row,
                prev,
                "raw"
            ))
            row["completed_s"] = row["dequeued"] / 1000
            row["frame"] = i + 1
        elif suite == "camera":
            check_row(
                row,
                i + 1,
                False
            )
            enrich(
                prev,
                row
            )
        else:
            if row["frame"] != i + 1 or row["end_ms"] <= prev["end_ms"]:
                raise ValueError("Invalid replay frame")
            row["interval_ms"] = row["end_ms"] - prev["end_ms"]
            # 回放只有相对时间，不能拿文件落盘时刻当作相机时间戳。
            row["completed_s"] = row["end_ms"] / 1000
    return raw[WARMUP:]


def analyze(
    root,
    suite,
    events
):
    rows = frames(
        root,
        suite
    )
    samples = read_csv(root / "schedule.csv")
    points = [r["time"] for r in samples]
    times = [r["completed_s"] for r in rows]
    result = {"fps": 1000 * len(rows) / sum(r["interval_ms"] for r in rows)}
    for key in ("interval_ms", "pipeline_ms", "completion_age_ms", "capture_gap_ms", "dq_age_ms"):
        if key in rows[0] and rows[0][key] >= 0:
            result[key] = statistics(r[key] for r in rows)
    result["missing"] = sum(r["sequence_step"] - 1 for r in rows) if suite == "raw" else None
    result["over50"] = [int(r["frame"]) for r in rows if r["interval_ms"] > 50]
    result["over100"] = [int(r["frame"]) for r in rows if r["interval_ms"] > 100]
    result["windows"] = []
    if suite == "fixed":
        return result
    for event in events:
        if not times[0] + 0.25 < event < times[-1] - 0.25:
            continue
        left, right = event - 0.25, event + 0.25
        group = rows[bisect_left(times, left):bisect_left(times, right)]
        window = samples[bisect_left(points, left):bisect_left(points, right)]
        if not group or len(window) < 2:
            raise ValueError("Incomplete event window")
        longest = max(
            group,
            key=lambda r: r["interval_ms"]
        )
        result["windows"].append({
            "event": event,
            "frame": longest["frame"],
            "offset_ms": 1000 * (longest["completed_s"] - event),
            "interval_ms": longest["interval_ms"],
            "pipeline_max": max(r.get("pipeline_ms", 0) for r in group),
            "over50": sum(r["interval_ms"] > 50 for r in group),
            "observer_gap_ms": max(s["gap_ms"] for s in window),
            "main_wait_ms": (window[-1]["wait_ns"] - window[0]["wait_ns"]) / 1e6
        })
    return result


if __name__ == "__main__":
    print(json.dumps(
        analyze(
            Path(sys.argv[1]),
            sys.argv[2],
            disconnects(Path(sys.argv[3]))
        ),
        indent=2
    ))
