"""汇总 H5.6 固定输入的分手数延迟与逐轮吞吐，保留全部稳态样本。"""
import csv
import math
import sys
from pathlib import Path

from analyze_camera_architecture import distribution


def load_run(prefix):
    log = prefix.with_suffix(".log").read_text()
    backend = "CUDA" if prefix.name.startswith("gpu") else "CPU"
    for marker in (
        "Pose processing " + backend,
        "Capture FOURCC: FFV1",
        "Actual capture: 360x640",
        "Source FPS: 30;",
        "Frames: 360",
    ):
        if marker not in log:
            raise ValueError(f"{prefix} missing {marker}")
    hashes = [line for line in log.splitlines() if "sha256" in line]
    with prefix.with_suffix(".csv").open() as stream:
        rows = [
            {key: float(value) for key, value in row.items()}
            for row in csv.DictReader(stream)
        ]
    if [row["frame"] for row in rows] != list(range(1, 361)):
        raise ValueError(f"{prefix} invalid frame sequence")
    counts = []
    for row in rows:
        if row["progress_logged"] or not all(map(math.isfinite, row.values())):
            raise ValueError(f"{prefix} invalid timing")
        counts.append((row["scene_person_count"], row["scene_hand_count"], row["scene_pose_batches"]))
    for previous, row in zip(rows[59:], rows[60:]):
        row["interval"] = row["end_ms"] - previous["end_ms"]
        if row["interval"] <= 0:
            raise ValueError(f"{prefix} nonmonotonic end_ms")
        row["pose"] = row["scene_roi_prepare_ms"] + row["scene_rtmpose_ms"]
    return (hashes, counts), rows[60:]


def summarize(rows):
    metrics = []
    for key in ("pose", "scene_hand_end_ms", "pipeline_ms", "interval"):
        stats = distribution(row[key] for row in rows)
        metrics.append(" ".join(f"{stats[p]:.3f}" for p in ("p50", "p95", "p99", "max")))
    fps = 1000 * len(rows) / sum(row["interval"] for row in rows)
    last = sum(int(row["scene_yolo_last"]) for row in rows)
    stalls = sum(row["interval"] > 50 for row in rows)
    return f"{len(rows)} {fps:.2f} {last} {stalls} " + " | ".join(metrics)


def main(directory):
    baseline = None
    print("n fps yolo_last >50ms | p50 p95 p99 max for pose, hands, pipeline, interval (ms)")
    for mode in ("cpu", "gpu"):
        pooled = []
        for index in range(1, 4):
            name = f"{mode}{index}"
            signature, rows = load_run(directory / name)
            if baseline is None:
                baseline = signature
            if signature != baseline:
                raise ValueError(f"{name} engine or count sequence changed")
            print(
                name,
                summarize(rows)
            )
            pooled.extend(rows)
        print(
            mode,
            summarize(pooled)
        )
        for count in sorted({row["scene_hand_count"] for row in pooled}):
            group = [row for row in pooled if row["scene_hand_count"] == count]
            print(
                f"{count:g} hands",
                summarize(group)
            )


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/h56"))
