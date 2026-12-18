"""H5.10.2 固定批次对照。关闭手部 Graph，单独测动态切换、流水线、串并行及摄像头。"""
import argparse
import csv
import json
import re
import subprocess
from pathlib import Path

from analyze_camera_architecture import distribution
from analyze_h510 import analyze
from benchmark_h59 import ORDERS, collect, stats
from benchmark_h510 import BINARY, batch_changes, batch_stats, settings

MODES = ("dynamic", "fixed", "serial")
ORDER = {
    "fixed": ORDERS["fixed"],
    "camera": (0, 1, 1, 0),
    "trace": (0, 1, 2),
    "isolated": (0, 1, 1, 0)
}


def configuration(
    prefix,
    mode,
    suite
):
    text = settings(
        prefix,
        "h58",
        suite
    )
    lines = [line for line in text.splitlines() if not line.strip().startswith("pose_fixed_batches:")]
    return "\n".join(lines).replace(
        "    parallel: 1",
        f"    parallel: {int(mode != 'serial')}\n    pose_fixed_batches: {int(mode != 'dynamic')}"
    ) + "\n"


def run(
    prefix,
    mode,
    suite
):
    if suite == "isolated":
        command = [BINARY.parents[1] / "benchmark_pose_switch"]
        if mode == "fixed":
            command.append("--fixed")
        with prefix.with_suffix(".csv").open("x") as out, prefix.with_suffix(".log").open("x") as log:
            subprocess.run(
                command,
                check=True,
                stdout=out,
                stderr=log
            )
        return
    text = configuration(
        prefix,
        mode,
        suite
    )
    run_video(
        prefix,
        text,
        suite
    )


def run_video(
    prefix,
    text,
    suite
):
    path = prefix.with_suffix(".yaml")
    with path.open("x") as file:
        file.write(text)
    command = [BINARY, path]
    if suite == "trace":
        command = [
            "nsys", "profile", "--trace=cuda,nvtx", "--cuda-graph-trace=node",
            "--sample=none", "--cpuctxsw=none", "--export=sqlite", "-o", prefix,
            *command
        ]
    with prefix.with_suffix(".log").open("x") as log:
        subprocess.run(
            command,
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT
        )


def startup(
    prefix,
    mode
):
    log = prefix.with_suffix(".log").read_text()
    match = re.search(
        r"Pose runners=(\d+) init_ms=([\d.]+) io_bytes=(\d+) free_delta=(-?\d+)",
        log
    )
    expected = 1 if mode == "dynamic" else 4
    if not match or int(match[1]) != expected or "fallback:" in log:
        raise ValueError(f"Unexpected runners {prefix}")
    for marker in ("Hand graphs detector=0 pose_batches=0", "Detector CUDA mode=1", "Pose processing CUDA"):
        if marker not in log.splitlines():
            raise ValueError(f"Missing {marker}")
    return {
        "init_ms": float(match[2]),
        "io_mib": int(match[3]) / 2**20,
        "free_delta_mib": int(match[4]) / 2**20
    }


def summarize(rows):
    result = stats(rows)
    result["pose_by_batch_ms"] = batch_stats(rows)
    # 零手帧无需切换，计入其余帧，便于与整体耗时按帧数加权核对。
    result["switch_pipeline_ms"] = distribution(r["pipeline_ms"] for r in rows if r["changed"])
    result["other_pipeline_ms"] = distribution(r["pipeline_ms"] for r in rows if not r["changed"])
    result["yolo"] = distribution(r["scene_yolo_ms"] for r in rows)
    result["by_hands"] = {}
    for count in sorted({int(r["scene_hand_count"]) for r in rows}):
        subset = [r for r in rows if r["scene_hand_count"] == count]
        result["by_hands"][count] = stats(subset)
    return result


def isolated(rows):
    if len(rows) != 1280:
        raise ValueError("Incomplete pose benchmark")
    for i, row in enumerate(rows):
        if int(row["batch"]) != 1 + i // 2 % 2 or int(row["changed"]) != int(i % 2 == 0):
            raise ValueError("Unexpected batch pattern")
    return rows[80:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "suite",
        choices=ORDER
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
    baseline = None
    report = {}
    for index, slot in enumerate(ORDER[args.suite]):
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
        with prefix.with_suffix(".csv").open() as stream:
            raw = list(csv.DictReader(stream))
        if args.suite == "isolated":
            groups[mode].extend(isolated(raw))
            continue
        info = startup(
            prefix,
            mode
        )
        if args.suite == "trace":
            if len(raw) != 120 or not prefix.with_suffix(".sqlite").is_file():
                raise ValueError(f"Incomplete trace {name}")
            continue
        signature, rows = collect(
            prefix,
            1,
            live,
            True
        )
        if baseline is None:
            baseline = signature
        if signature != baseline:
            raise ValueError("Engine or fixed frame counts changed")
        changes = list(batch_changes(int(float(r["scene_hand_count"])) for r in raw))
        for row in rows:
            row["changed"] = changes[int(row["frame"]) - 1]
        groups[mode].extend(rows)
        report[name] = {**info, **summarize(rows)}
    if args.suite == "trace":
        analyze(
            root,
            MODES,
            detector_mode="h58"
        )
        return
    for mode, rows in groups.items():
        if not rows:
            continue
        if args.suite == "isolated":
            report[mode] = {
                f"{n}_{changed}": {
                    key: distribution(float(r[key]) for r in rows if r["batch"] == n and r["changed"] == changed)
                    for key in ("shape_us", "enqueue_us", "total_us")
                }
                for n in ("1", "2") for changed in ("0", "1")
            }
        else:
            report[mode] = summarize(rows)
    report_text = json.dumps(
        report,
        indent=2
    )
    (root / "summary.json").write_text(report_text)


if __name__ == "__main__":
    main()
