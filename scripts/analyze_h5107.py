"""H5.10.7 按连续帧窗口统计帧龄、完成间隔、分支等待和系统状态，保留长尾明细。"""
from collections import Counter
import csv
import json
from pathlib import Path
import sys

from analyze_camera_architecture import distribution
from analyze_h553 import check_row, interval, WARMUP
from benchmark_h5106 import verify
from benchmark_h5107 import FRAMES, MODE

WINDOW = 1800
FIELDS = (
    "interval_ms", "capture_gap_ms", "age_change_ms", "completion_age_ms", "read_age_ms",
    "grab_ms", "retrieve_ms", "geometry_ms", "prepare_ms", "queue_wait_ms", "acquire_ms",
    "pipeline_ms", "scene_rtmdet_ms", "scene_rtmpose_ms", "scene_yolo_ms",
    "scene_hand_end_ms", "scene_join_wait_ms", "unattributed_ms"
)


def read_csv(path):
    with path.open() as stream:
        return [{key: float(value) for key, value in row.items()} for row in csv.DictReader(stream)]


def enrich(
    previous,
    row
):
    row.update(interval(
        previous,
        row
    ))
    row["capture_gap_ms"] = row["capture_timestamp_ms"] - previous["capture_timestamp_ms"]
    row["age_change_ms"] = row["completion_age_ms"] - previous["completion_age_ms"]
    if row["capture_gap_ms"] <= 0 or min(previous["completion_age_ms"], row["read_age_ms"], row["completion_age_ms"]) < 0:
        raise ValueError(f"Invalid camera timestamp at {row['frame']}")
    row["completed_s"] = (row["capture_timestamp_ms"] + row["completion_age_ms"]) / 1000


def statistics(values):
    ordered = sorted(values)
    result = distribution(ordered)
    position = (len(ordered) - 1) * 0.999
    low = int(position)
    result["p999"] = ordered[low] + (ordered[min(low + 1, len(ordered) - 1)] - ordered[low]) * (position - low)
    return result


def summarize(rows):
    result = {field: statistics(r[field] for r in rows) for field in FIELDS}
    result["fps"] = 1000 / result["interval_ms"]["mean"]
    result["yolo_last"] = sum(int(r["scene_yolo_last"]) for r in rows)
    result["hands"] = Counter(int(r["scene_hand_count"]) for r in rows)
    for field in ("interval_ms", "completion_age_ms", "capture_gap_ms"):
        for threshold in (50, 100):
            result[f"{field}_over{threshold}"] = sum(r[field] > threshold for r in rows)
    return result


def segment(
    rows,
    samples
):
    result = summarize(rows)
    start = rows[0]["completed_s"] - rows[0]["interval_ms"] / 1000
    end = rows[-1]["completed_s"]
    valid = [s for s in samples if start < s["time"] <= end]
    if not valid:
        raise ValueError("Missing telemetry")
    result["seconds"] = end - start
    for field in ("mhz", "gpu_pct", "temp_c", "gpu_soc_w", "rss_mib"):
        result[field] = distribution(s[field] for s in valid)
    result["frequencies"] = Counter(s["mhz"] for s in valid)
    return result


def analyze(root):
    prefix = root / "continuous"
    meta = json.loads((root / "meta.json").read_text())
    engines = verify(
        prefix,
        MODE
    )
    if engines != meta["engines"] or meta["limits"] != meta["after"]:
        raise ValueError("Inconsistent run metadata")
    log = prefix.with_suffix(".log").read_text().splitlines()
    for marker in (
        f"Frames: {FRAMES}", "Actual capture: 1280x720; backend: V4L2",
        "Source FPS: 30; writer FPS: 30", "Capture FOURCC: MJPG",
        "Capture buffers: requested=2, actual=2"
    ):
        if log.count(marker) != 1:
            raise ValueError(f"Unexpected log marker: {marker}")
    raw = read_csv(prefix.with_suffix(".csv"))
    if len(raw) != FRAMES:
        raise ValueError("Incomplete run")
    for i, row in enumerate(raw):
        check_row(
            row,
            i + 1,
            False
        )
        if i >= WARMUP:
            enrich(
                raw[i - 1],
                row
            )
    rows = raw[WARMUP:]
    samples = read_csv(root / "system.csv")
    result = segment(
        rows,
        samples
    )
    result["sample_gap_max_s"] = max(b["time"] - a["time"] for a, b in zip(samples, samples[1:]))
    result["windows"] = [
        segment(
            rows[i:i + WINDOW],
            samples
        ) for i in range(0, len(rows), WINDOW)
    ]
    result["by_hands"] = {
        count: summarize([r for r in rows if r["scene_hand_count"] == count])
        for count in result["hands"]
    }
    tails = [r for r in rows if r["interval_ms"] > 50]
    if tails:
        result["tails"] = summarize(tails)
        result["acquire_larger"] = sum(r["acquire_ms"] > r["pipeline_ms"] for r in tails)
        # 事后检查本次观测到的约 40 秒节律，仅供定位，不能当作独立验证。
        anchor = tails[0]["completed_s"]
        cycles = Counter()
        for row in tails:
            offset = row["completed_s"] - anchor
            cycle = round(offset / 40.1)
            if abs(offset - cycle * 40.1) <= 0.2:
                cycles[cycle] += 1
        result["cycles_40s"] = cycles
    events = [r for r in rows if r["interval_ms"] > 50 or r["completion_age_ms"] > 100 or r["capture_gap_ms"] > 50]
    with (root / "events.csv").open("w") as out:
        writer = csv.DictWriter(
            out,
            fieldnames=rows[0].keys()
        )
        writer.writeheader()
        writer.writerows(events)
    return result


if __name__ == "__main__":
    print(json.dumps(
        analyze(Path(sys.argv[1])),
        indent=2
    ))
