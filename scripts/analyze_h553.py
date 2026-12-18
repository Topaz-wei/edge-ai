#!/usr/bin/env python3
"""分析 H5.5.3 的分支完成顺序、主线程等待和日志长尾，所有时间均为主机墙钟。"""
import argparse
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path

from analyze_camera_architecture import distribution, validate_read_timing

WARMUP = 60
RUNS = ("on1", "off1", "off2", "on2", "continuous")
POST = ("bookkeeping_ms", "progress_write_ms", "progress_flush_ms", "release_ms")


def interval(
    previous,
    current
):
    # N 帧完成之后的输出与释放计入 N+1 的完成间隔。队列等待可能与这些阶段重叠。
    delta = current["end_ms"] - previous["end_ms"]
    accounted = sum(previous[key] for key in POST) + current["acquire_ms"] + current["pipeline_ms"]
    if delta <= 0 or delta - accounted < -0.00001:
        raise ValueError("Inconsistent consumer interval")
    result = {
        "interval_ms": delta,
        "previous_logged": previous["progress_logged"],
        "unattributed_ms": max(0, delta - accounted),
        "after_boundary": int(previous["frame"] % 30 == 0),
    }
    for key in POST:
        result["previous_" + key] = previous[key]
    return result


def check_row(
    row,
    index,
    enabled
):
    validate_read_timing(row)
    if not all(math.isfinite(v) for v in row.values()) or row["frame"] != index:
        raise ValueError(f"Invalid samples at {index}")
    if row["draw_ms"] + row["encode_ms"] + row["display_ms"]:
        raise ValueError("Expected headless run")
    logged = enabled and (index == 1 or index % 30 == 0)
    if row["progress_logged"] != logged:
        raise ValueError(f"Wrong log cadence at {index}")
    if not logged and (row["progress_write_ms"] or row["progress_flush_ms"]):
        raise ValueError("Unexpected log time")
    delta = row["scene_yolo_end_ms"] - row["scene_hand_end_ms"]
    if abs(abs(delta) - row["scene_branch_gap_ms"]) > 0.000002:
        raise ValueError("Invalid branch gap")
    if delta and row["scene_yolo_last"] != (delta > 0):
        raise ValueError("Invalid branch order")
    if row["scene_join_pending"] not in (0, 1) or row["scene_yolo_last"] not in (0, 1):
        raise ValueError("Expected binary branch flags")
    if not row["scene_join_pending"] and row["scene_join_wait_ms"]:
        raise ValueError("Unexpected wait for ready result")
    if max(row["scene_yolo_end_ms"], row["scene_hand_end_ms"]) > row["pipeline_ms"] + 0.000002:
        raise ValueError("Branch exceeds pipeline duration")
    if math.ceil(row["scene_hand_count"] / 4) != row["scene_pose_batches"]:
        raise ValueError("Invalid pose batch count")


def read_run(
    root,
    name
):
    frames = 1860 if name == "continuous" else 960
    enabled = not name.startswith("off")
    log = (root / f"{name}.log").read_text()
    config = (root / f"{name}.yaml").read_text()
    required = [
        f"Frames: {frames}",
        "Source FPS: 30; writer FPS: 30",
        "Capture FOURCC: MJPG",
        "Capture buffers: requested=2, actual=2",
        "Actual capture: 1280x720; backend: V4L2"
    ]
    if not all(item in log.splitlines() for item in required):
        raise ValueError(f"Bad capture metadata: {name}")
    if "parallel: 1" not in config or f"progress_log: {int(enabled)}" not in config:
        raise ValueError(f"Unexpected configuration: {name}")
    hashes = re.findall(
        r"(?:engine_sha256: | sha256=)([a-f0-9]{64})",
        log
    )
    if len(hashes) != 3:
        raise ValueError("Missing engines")
    with (root / f"{name}.csv").open() as file:
        rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(file)]
    if len(rows) != frames:
        raise ValueError(f"Incomplete CSV: {name}")
    for i, row in enumerate(rows):
        check_row(
            row,
            i + 1,
            enabled
        )
        if i >= WARMUP:
            detail = interval(
                rows[i - 1],
                row
            )
            row.update(detail)
            row["run"] = name
    return rows[WARMUP:], hashes


def branch(rows):
    counts = Counter()
    for row in rows:
        delta = row["scene_yolo_end_ms"] - row["scene_hand_end_ms"]
        counts["yolo" if delta > 0 else "hand" if delta < 0 else "tie"] += 1
    return {
        "n": len(rows),
        "last": dict(counts),
        "pending": int(sum(r["scene_join_pending"] for r in rows)),
        "wait_when_pending": distribution(r["scene_join_wait_ms"] for r in rows if r["scene_join_pending"]),
        **{key: distribution(r[key] for r in rows) for key in (
            "scene_branch_gap_ms", "scene_yolo_end_ms", "scene_hand_end_ms",
            "scene_join_wait_ms", "pipeline_ms"
        )}
    }


def describe(rows):
    intervals = distribution(r["interval_ms"] for r in rows)
    counts = sorted({int(r["scene_hand_count"]) for r in rows})
    result = {
        "fps": 1000 / intervals["mean"],
        "interval_ms": intervals,
        "over50": sum(r["interval_ms"] > 50 for r in rows),
        "over100": sum(r["interval_ms"] > 100 for r in rows),
        "age_ms": distribution(r["completion_age_ms"] for r in rows if r["completion_age_ms"] >= 0),
        "branches": branch(rows),
        "by_hands": {n: branch([r for r in rows if r["scene_hand_count"] == n]) for n in counts},
        "boundary_ms": distribution(r["interval_ms"] for r in rows if r["after_boundary"]),
        "other_ms": distribution(r["interval_ms"] for r in rows if not r["after_boundary"]),
        "tails_after_boundary": sum(r["interval_ms"] > 50 and r["after_boundary"] == 1 for r in rows)
    }
    for key in ("previous_progress_write_ms", "previous_progress_flush_ms"):
        result[key] = distribution(r[key] for r in rows if r["previous_logged"])
    for key in ("previous_bookkeeping_ms", "previous_release_ms", "acquire_ms", "unattributed_ms",
                "read_ms", "prepare_ms", "queue_wait_ms"):
        result[key] = distribution(r[key] for r in rows)
    return result


def analyze(root):
    data = {}
    reference = None
    for name in RUNS:
        rows, hashes = read_run(
            root,
            name
        )
        if reference is not None and hashes != reference:
            raise ValueError("Engine identities changed")
        reference = hashes
        data[name] = rows
    all_rows = [r for group in data.values() for r in group]
    report = {name: describe(rows) for name, rows in data.items()}
    for key in ("on", "off"):
        report[key] = describe(data[key + "1"] + data[key + "2"])
    report["all"] = describe(all_rows)
    report["engine_sha256"] = reference
    report["tails"] = [r for r in all_rows if r["interval_ms"] > 50]
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory",
        type=Path
    )
    print(json.dumps(
        analyze(parser.parse_args().directory),
        indent=2,
        allow_nan=False
    ))
