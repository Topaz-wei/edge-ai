"""按帧龄组成、完成间隔和同帧分支顺序分析 H5.10.4，保留全部长尾帧。"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from analyze_camera_architecture import distribution
from analyze_h553 import check_row, describe, interval
from benchmark_h5104 import FRAMES, MODES, ORDER, WARMUP, verify

PHASES = ("geometry_ms", "prepare_ms", "queue_wait_ms", "pipeline_ms")
DETAILS = (
    "grab_ms", "retrieve_ms", "geometry_ms", "scene_shared_upload_ms",
    "scene_yolo_ms", "scene_rtmdet_ms", "scene_roi_prepare_ms", "scene_rtmpose_ms",
    "scene_mapping_ms", "post_read_ms"
)


def add_timing(
    row,
    previous,
    camera
):
    row.update(interval(
        previous,
        row
    ))
    if not camera:
        return
    # grab 和 retrieve 的时间线与读出帧龄重叠，避免重复累加。
    if row["read_age_ms"] >= 0 and row["completion_age_ms"] >= 0:
        row["post_read_ms"] = row["completion_age_ms"] - row["read_age_ms"]
        row["residual_ms"] = row["post_read_ms"] - sum(row[key] for key in PHASES)
        if row["residual_ms"] < -0.01:
            raise ValueError("Inconsistent frame age")
    if min(row["capture_timestamp_ms"], previous["capture_timestamp_ms"]) > 0:
        row["capture_gap_ms"] = row["capture_timestamp_ms"] - previous["capture_timestamp_ms"]


def read(
    prefix,
    suite
):
    with prefix.with_suffix(".csv").open() as file:
        rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(file)]
    if len(rows) != FRAMES[suite]:
        raise ValueError(f"Truncated run {prefix}")
    for index, row in enumerate(rows):
        check_row(
            row,
            index + 1,
            False
        )
        if index >= WARMUP:
            add_timing(
                row,
                rows[index - 1],
                suite == "camera"
            )
            row["run"] = prefix.name
    return rows


def summary(rows):
    report = describe(rows)
    # 只描述长间隔中较大的墙钟分量，不能据此归因到底层硬件。
    components = Counter()
    for row in rows:
        if row["interval_ms"] <= 50:
            continue
        if row["acquire_ms"] > row["pipeline_ms"]:
            components["acquire"] += 1
        elif row["scene_yolo_end_ms"] > row["scene_hand_end_ms"]:
            components["yolo_last"] += 1
        elif row["scene_yolo_end_ms"] < row["scene_hand_end_ms"]:
            components["hand_last"] += 1
        else:
            components["tie"] += 1
    report["over50_components"] = dict(components)
    for field in DETAILS + ("capture_gap_ms", "residual_ms", "read_age_ms"):
        report[field] = distribution(
            row[field] for row in rows if field in row and (row[field] >= 0 or field == "residual_ms")
        )
    report["age_over100"] = sum(row["completion_age_ms"] > 100 for row in rows)
    report["capture_over50"] = sum(row.get("capture_gap_ms", 0) > 50 for row in rows)
    report["capture_nonpositive"] = sum(row.get("capture_gap_ms", 1) <= 0 for row in rows)
    for count, group in report["by_hands"].items():
        subset = [r for r in rows if r["scene_hand_count"] == count]
        group["age_ms"] = distribution(r["completion_age_ms"] for r in subset if r["completion_age_ms"] >= 0)
        group["post_read_ms"] = distribution(r["post_read_ms"] for r in subset if "post_read_ms" in r)
    return report


def analyze(root):
    metadata = json.loads((root / "metadata.json").read_text())
    suite = metadata["suite"]
    if metadata["order"] != list(ORDER):
        raise ValueError("Unexpected schedule")
    groups = {mode: [] for mode in MODES}
    baseline = None
    report = {}
    tails = []
    for number, mode in enumerate(ORDER, 1):
        prefix = root / f"gpu-{number}-{mode}"
        hashes = verify(
            prefix,
            mode,
            suite
        )
        if hashes != metadata["engines"]:
            raise ValueError(f"Different engines in {prefix}")
        rows = read(
            prefix,
            suite
        )
        if suite == "fixed":
            counts = [
                (r["scene_person_count"], r["scene_hand_count"], r["scene_pose_batches"]) for r in rows
            ]
            if baseline is None:
                baseline = counts
            if baseline != counts:
                raise ValueError(f"Different counts in {prefix}")
        steady = rows[WARMUP:]
        report[prefix.name] = summary(steady)
        groups[mode].extend(steady)
        tails.extend(
            r for r in steady if r["interval_ms"] > 50 or r["completion_age_ms"] > 100
        )
    for mode, rows in groups.items():
        report[mode] = summary(rows)
    text = json.dumps(
        report,
        indent=2
    )
    (root / "summary.json").write_text(text)
    with (root / "tails.csv").open("w") as file:
        fields = sorted({key for rows in groups.values() for row in rows for key in row})
        writer = csv.DictWriter(
            file,
            fields
        )
        writer.writeheader()
        writer.writerows(tails)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory",
        type=Path
    )
    analyze(parser.parse_args().directory)
