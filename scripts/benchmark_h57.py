"""用 H5.4 固定视频对照两条手部 Graph，校验实际启用状态并汇总逐帧耗时。"""
import argparse
import subprocess
from pathlib import Path

from analyze_camera_architecture import distribution
from analyze_h56 import load_run

ROOT = Path(__file__).resolve().parents[1]
MODES = {"base": (0, 0), "det": (1, 0), "pose": (0, 1), "both": (1, 1)}
# 四轮中每种配置各占一次每个运行位置。
ORDERS = ("base det both pose", "det pose base both", "pose both det base", "both base pose det")


def run(
    prefix,
    mode
):
    detector, pose = MODES[mode]
    source = ROOT / "outputs/h54-20261217/cycle.avi"
    if not source.is_file():
        raise FileNotFoundError(source)
    template = (ROOT / "configs/person-hands-benchmark.yaml").read_text()
    lines = []
    for line in template.splitlines():
        key = line.strip().split(":")[0]
        if key.startswith("capture_") or key in ("detector_graph", "pose_graph"):
            continue
        # H5.7 的四组都沿用 H5.6 的 CPU 检测输入。
        if key == "detector_cuda":
            line = "    detector_cuda: 0"
        elif key == "source":
            line = f'source: "{source}"'
        elif key == "max_frames":
            line = "max_frames: 360"
        elif key == "timing_csv":
            line = f'timing_csv: "{prefix}.csv"'
        elif key == "input_stage":
            line = "    input_stage: business"
        elif key == "pose_cuda":
            lines.append(f"    detector_graph: {detector}")
            lines.append(f"    pose_graph: {pose}")
        resolved = line.replace(
            '"../',
            f'"{ROOT}/'
        )
        lines.append(resolved)
    path = prefix.with_suffix(".yaml")
    with path.open("x") as config:
        config.write("\n".join(lines) + "\n")
    with prefix.with_suffix(".log").open("x") as log:
        subprocess.run(
            [ROOT / "build-shared/tensorrt-yolo/edge_video", path],
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT
        )


def measure(
    prefix,
    mode
):
    detector, pose = MODES[mode]
    log = prefix.with_suffix(".log").read_text()
    marker = f"Hand graphs detector={detector} pose_batches={pose * 4}"
    if marker not in log or "Graph fallback" in log:
        raise ValueError(f"{prefix} Graph setting mismatch")
    config = prefix.with_suffix(".yaml").read_text().splitlines()
    for field in ("    parallel: 1", "    graph: 1", "    pose_cuda: 1", "progress_log: 0", "display: 0"):
        if field not in config:
            raise ValueError(f"{prefix} missing {field}")
    return load_run(prefix)


def summary(rows):
    fps = 1000 * len(rows) / sum(row["interval"] for row in rows)
    stats = []
    for key in ("scene_rtmdet_ms", "pose", "pipeline_ms", "interval"):
        values = distribution(row[key] for row in rows)
        stats.append("/".join(f"{values[p]:.3f}" for p in ("p50", "p99", "max")))
    stalls = sum(row["interval"] > 50 for row in rows)
    mean_ms = sum(row["pipeline_ms"] for row in rows) / len(rows)
    yolo_last = sum(int(row["scene_yolo_last"]) for row in rows)
    return f"{len(rows)} {fps:.2f} {stalls} {mean_ms:.3f} {yolo_last} " + " ".join(stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory",
        type=Path
    )
    parser.add_argument(
        "--analyze",
        action="store_true"
    )
    args = parser.parse_args()
    directory = args.directory.resolve()
    directory.mkdir(
        parents=True,
        exist_ok=True
    )
    baseline = None
    groups = {mode: [] for mode in MODES}
    print("mode n FPS >50ms pipeline_mean yolo_last det/pose/pipeline/interval each P50/P99/max ms")
    for index, order in enumerate(
        ORDERS,
        1
    ):
        for mode in order.split():
            prefix = directory / f"gpu-{mode}-{index}"
            if not args.analyze:
                run(
                    prefix,
                    mode
                )
            signature, rows = measure(
                prefix,
                mode
            )
            if baseline is None:
                baseline = signature
            if baseline != signature:
                raise ValueError(f"{prefix} engine or count sequence changed")
            groups[mode].extend(rows)
            print(
                prefix.name,
                summary(rows),
                flush=True
            )
    for mode, rows in groups.items():
        print(
            mode,
            summary(rows)
        )
        for hands in sorted({row["scene_hand_count"] for row in rows}):
            subset = [row for row in rows if row["scene_hand_count"] == hands]
            print(
                f"{mode}-{hands:g}hands",
                summary(subset)
            )


if __name__ == "__main__":
    main()
