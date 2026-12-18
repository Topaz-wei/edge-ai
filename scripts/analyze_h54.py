#!/usr/bin/env python3
"""汇总 H5.4 逐轮与合并结果，按帧完成间隔计算吞吐，保留全部稳态样本。"""
import argparse
import csv
import json
import math
import re
import statistics
from collections import Counter
from pathlib import Path

from analyze_camera_architecture import distribution, model_service_ms, validate_read_timing


def telemetry(path):
    for line in path.read_text().splitlines():
        cpu = re.search(
            r"CPU \[([^\]]+)\]",
            line
        )
        if not cpu:
            continue
        loads = [int(core.split("%")[0]) for core in cpu[1].split(",") if "%" in core]
        sample = {"cpu_percent": statistics.mean(loads)}
        for key in ("GR3D_FREQ", "EMC_FREQ"):
            match = re.search(
                key + r" (\d+)%",
                line
            )
            if match:
                sample[key] = int(match[1])
        yield sample


def aggregate(
    rows,
    stats
):
    metrics = {}
    for key in rows[0]:
        if key in ("start_ms", "end_ms", "capture_timestamp_ms") or not key.endswith("_ms"):
            continue
        values = [row[key] for row in rows if row[key] >= 0]
        if len(values) != len(rows) and key not in ("read_age_ms", "completion_age_ms"):
            raise ValueError(f"Negative duration: {key}")
        if values:
            metrics[key] = distribution(values)
    for key in ("cpu_percent", "GR3D_FREQ", "EMC_FREQ"):
        values = [sample[key] for sample in stats if key in sample]
        if values:
            metrics[key] = distribution(values)
    counts = Counter(int(row["scene_hand_count"]) for row in rows if "scene_hand_count" in row)
    hands = {}
    for count in sorted(counts):
        subset = [row for row in rows if row["scene_hand_count"] == count]
        hands[count] = {
            key: distribution(row[key] for row in subset)
            for key in ("scene_roi_prepare_ms", "scene_rtmpose_ms", "pipeline_ms", "interval_ms")
        }
    return {
        "fps": 1000 / metrics["interval_ms"]["mean"],
        "metrics": metrics,
        "by_hands": hands,
        "hand_histogram": dict(counts),
        "intervals_over_50ms": sum(row["interval_ms"] > 50 for row in rows)
    }


def read_run(
    path,
    meta,
    group,
    suite
):
    log = path.with_suffix(".log").read_text()
    fmt = "MJPG" if suite == "camera" else "FFV1"
    size = "1280x720" if suite == "camera" else "360x640"
    checks = [f"Capture FOURCC: {fmt}", f"Actual capture: {size}", "Source FPS: 30;"]
    if f"Frames: {meta['frames']}" not in log.splitlines():
        raise ValueError(f"Missing completion record: {path}")
    if suite == "camera":
        checks.append("Capture buffers: requested=2, actual=2")
    if not all(text in log for text in checks):
        raise ValueError(f"Unexpected source: {path}")
    with path.open() as stream:
        rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(stream)]
    if len(rows) != meta["frames"] or meta["warmup"] < 1:
        raise ValueError(f"Invalid frame count: {path}")
    for index, row in enumerate(rows):
        validate_read_timing(row)
        if not all(math.isfinite(value) for value in row.values()):
            raise ValueError(f"Nonfinite value: {path}")
        row["model_service_ms"] = model_service_ms(row)
        if row["frame"] != index + 1 or row["draw_ms"] + row["display_ms"] + row["encode_ms"]:
            raise ValueError(f"Frame sequence or output mismatch: {path}")
        if index:
            row["interval_ms"] = row["end_ms"] - rows[index - 1]["end_ms"]
            if row["interval_ms"] <= 0:
                raise ValueError(f"Non-monotonic time: {path}")
        if group != "A":
            batches = math.ceil(row["scene_hand_count"] / 4) if group != "B" else 0
            if row["scene_pose_batches"] != batches or bool(row["scene_rtmpose_ms"]) != bool(batches):
                raise ValueError(f"Unexpected pose scheduling: {path}")
    stats = list(telemetry(path.with_suffix(".stats")))
    if not stats or any("GR3D_FREQ" not in sample for sample in stats):
        raise ValueError(f"No telemetry: {path}")
    return rows[meta["warmup"]:], stats


def analyze(directory):
    meta = json.loads((directory / "metadata.json").read_text())
    results = {}
    reference = None
    expected_engines = {}
    for suite in ("fixed", "camera"):
        for group in "ABCD":
            pooled = []
            samples = []
            for number in range(1, len(meta["orders"]) + 1):
                tag = f"{suite}-{number}-{group}"
                # 确认四组使用同一组权重，且双检测没有加载姿态引擎。
                log = (directory / f"{tag}.log").read_text()
                hashes = re.findall(
                    r"(?:engine_sha256: | sha256=)([a-f0-9]{64})",
                    log
                )
                if len(hashes) != {"A": 1, "B": 2, "C": 3, "D": 3}[group]:
                    raise ValueError(f"Wrong engine count: {tag}")
                for index, digest in enumerate(hashes):
                    if expected_engines.setdefault(
                        index,
                        digest
                    ) != digest:
                        raise ValueError(f"Engine changed: {tag}")
                rows, stats = read_run(
                    directory / f"{tag}.csv",
                    meta,
                    group,
                    suite
                )
                if suite == "fixed" and group != "A":
                    sequence = [(r["scene_hand_count"], r["scene_person_count"]) for r in rows]
                    if reference is None:
                        reference = sequence
                    if sequence != reference:
                        raise ValueError(f"Replay counts differ: {tag}")
                results[tag] = aggregate(
                    rows,
                    stats
                )
                pooled.extend(rows)
                samples.extend(stats)
            results[f"{suite}-{group}"] = aggregate(
                pooled,
                samples
            )
    results["engine_sha256"] = expected_engines
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory",
        type=Path
    )
    root = parser.parse_args().directory
    print(json.dumps(
        analyze(root),
        indent=2,
        allow_nan=False
    ))
