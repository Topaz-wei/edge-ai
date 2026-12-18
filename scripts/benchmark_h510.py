"""H5.10：分别采集 CUDA 时间线、固定回放和摄像头数据，隔离 NMS 与仿射实现。"""
import argparse
import csv
from collections import defaultdict
import json
import subprocess
from pathlib import Path

from analyze_camera_architecture import distribution
from benchmark_h59 import ROOT, ORDERS, collect, config, stats

MODES = ("h58", "h59a", "h59")
BINARY = ROOT / "build-shared/tensorrt-yolo/edge_video"


def settings(
    prefix,
    mode,
    suite
):
    text = config(
        prefix,
        1 if mode == "h58" else 2,
        suite == "camera"
    )
    if mode != "h58":
        text = text.replace(
            "    pose_cuda: 1",
            f"    pose_cuda: 1\n    pose_affine_cuda: {int(mode == 'h59')}"
        )
    if suite == "trace":
        text = text.replace(
            "max_frames: 360",
            "max_frames: 120"
        )
    return text


def run(
    prefix,
    mode,
    suite
):
    path = prefix.with_suffix(".yaml")
    text = settings(
        prefix,
        mode,
        suite
    )
    with path.open("x") as stream:
        stream.write(text)
    command = [BINARY, path]
    if suite == "trace":
        command = [
            "nsys", "profile", "--trace=cuda,nvtx", "--cuda-graph-trace=node",
            "--sample=none", "--cpuctxsw=none", "--export=sqlite", "-o", prefix,
            *command
        ]
    with prefix.with_suffix(".log").open("x") as output:
        subprocess.run(
            command,
            check=True,
            stdout=output,
            stderr=subprocess.STDOUT
        )


def batch_changes(counts):
    # 初始形状为 1，零手不调用姿态模型，下一帧沿用上一有效批次。
    previous = 1
    for count in counts:
        yield count > 0 and min(count, 4) != previous
        if count:
            previous = (count - 1) % 4 + 1


def batch_stats(rows):
    groups = defaultdict(list)
    for row in rows:
        count = int(row["scene_hand_count"])
        if count and count <= 4:
            state = "switch" if row["changed"] else "same"
            groups[f"{count}_{state}"].append(row["scene_roi_prepare_ms"] + row["scene_rtmpose_ms"])
    return {key: distribution(values) for key, values in groups.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "suite",
        choices=("trace", "fixed", "camera")
    )
    parser.add_argument(
        "directory",
        type=Path
    )
    parser.add_argument(
        "--analyze",
        action="store_true"
    )
    args = parser.parse_args()
    root = args.directory.resolve()
    root.mkdir(
        parents=True,
        exist_ok=True
    )
    live = args.suite == "camera"
    groups = {mode: [] for mode in MODES}
    report = {}
    baseline = None
    order = [0, 1, 2] if args.suite == "trace" else ORDERS[args.suite]
    for index, slot in enumerate(order):
        mode = MODES[slot]
        name = ("off" if live else "gpu") + f"-{index + 1}-{mode}"
        prefix = root / name
        print(
            name,
            flush=True
        )
        if not args.analyze:
            run(
                prefix,
                mode,
                args.suite
            )
        lines = prefix.with_suffix(".log").read_text().splitlines()
        affine = "CUDA" if mode == "h59" else "CPU"
        if f"Pose affine {affine}" not in lines or "Hand graphs detector=0 pose_batches=0" not in lines:
            raise ValueError(f"Unexpected runtime settings in {name}")
        if args.suite == "trace":
            if "Frames: 120" not in lines or not prefix.with_suffix(".sqlite").is_file():
                raise ValueError(f"Missing trace {name}")
            continue
        signature, rows = collect(
            prefix,
            1 if mode == "h58" else 2,
            live,
            True
        )
        if baseline is None:
            baseline = signature
        if signature != baseline:
            raise ValueError(f"{name} engine or fixed counts differ")
        with prefix.with_suffix(".csv").open() as stream:
            counts = [int(float(row["scene_hand_count"])) for row in csv.DictReader(stream)]
        changes = list(batch_changes(counts))
        for row in rows:
            row["changed"] = changes[int(row["frame"]) - 1]
        groups[mode].extend(rows)
        report[name] = stats(rows)
    if args.suite == "trace":
        return
    for mode, rows in groups.items():
        result = stats(rows)
        result["pose_by_batch_ms"] = batch_stats(rows)
        result["by_hands"] = {
            count: stats([row for row in rows if row["scene_hand_count"] == count])
            for count in sorted({int(row["scene_hand_count"]) for row in rows})
        }
        report[mode] = result
    summary = json.dumps(
        report,
        indent=2
    )
    (root / "summary.json").write_text(summary)


if __name__ == "__main__":
    main()
