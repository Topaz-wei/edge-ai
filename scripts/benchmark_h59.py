"""H5.8、H5.9 三组交叉对照。固定回放与摄像头分开运行，后者不保存画面。"""
import argparse
import json
import re
import subprocess
from pathlib import Path

from analyze_h553 import describe, read_run
from analyze_h56 import load_run
from analyze_camera_architecture import distribution

ROOT = Path(__file__).resolve().parents[1]
ORDERS = {"fixed": (0, 1, 2, 1, 2, 0, 2, 0, 1), "camera": (0, 1, 2, 2, 1, 0)}


def config(
    prefix,
    mode,
    live
):
    source = ROOT / "outputs/h54-20261217/cycle.avi"
    if not live and not source.is_file():
        raise FileNotFoundError(source)
    lines = []
    for line in (ROOT / "configs/person-hands-benchmark.yaml").read_text().splitlines():
        key = line.strip().split(":")[0]
        if key in ("detector_cuda", "detector_graph", "pose_graph"):
            continue
        if not live and key.startswith("capture_"):
            continue
        if key == "source" and not live:
            line = f'source: "{source}"'
        elif key == "input_stage" and not live:
            line = "    input_stage: business"
        elif key == "max_frames":
            line = "max_frames: 960" if live else "max_frames: 360"
        elif key == "timing_csv":
            line = f'timing_csv: "{prefix}.csv"'
        elif key == "pose_cuda":
            lines.append(f"    detector_cuda: {mode}")
            lines.append("    detector_graph: 0")
            lines.append("    pose_graph: 0")
        resolved = line.replace(
            '"../',
            f'"{ROOT}/'
        )
        lines.append(resolved)
    for field in ("    parallel: 1", "    graph: 1", "    pose_cuda: 1", "progress_log: 0", "display: 0"):
        if field not in lines:
            raise ValueError(field)
    return "\n".join(lines) + "\n"


def collect(
    prefix,
    mode,
    live,
    analyze
):
    path = prefix.with_suffix(".yaml")
    log = prefix.with_suffix(".log")
    if not analyze:
        settings = config(
            prefix,
            mode,
            live
        )
        with path.open("x") as stream:
            stream.write(settings)
        with log.open("x") as output:
            subprocess.run(
                [ROOT / "build-shared/tensorrt-yolo/edge_video", path],
                stdout=output,
                stderr=subprocess.STDOUT,
                check=True
            )
    content = log.read_text()
    for marker in (f"Detector CUDA mode={mode}", "Hand graphs detector=0 pose_batches=0", "Pose processing CUDA"):
        if marker not in content.splitlines():
            raise ValueError(f"{prefix} missing {marker}")
    hashes = re.findall(
        r"(?:engine_sha256: | sha256=)([a-f0-9]{64})",
        content
    )
    if len(hashes) != 3:
        raise ValueError("Missing engine hash")
    if live:
        rows, _ = read_run(
            prefix.parent,
            prefix.name
        )
        return hashes, rows
    signature, rows = load_run(prefix)
    for row in rows:
        row["interval_ms"] = row["interval"]
    return (hashes, signature), rows


def stats(rows):
    result = {}
    for key in ("pipeline_ms", "scene_rtmdet_ms", "prepare_ms", "scene_shared_upload_ms", "interval_ms"):
        result[key] = distribution(r[key] for r in rows)
    result["age_ms"] = distribution(r["completion_age_ms"] for r in rows if r["completion_age_ms"] >= 0)
    result["fps"] = 1000 / result["interval_ms"]["mean"]
    result["over50"] = sum(r["interval_ms"] > 50 for r in rows)
    result["over100"] = sum(r["interval_ms"] > 100 for r in rows)
    result["yolo_last"] = sum(int(r["scene_yolo_last"]) for r in rows)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "suite",
        choices=ORDERS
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
    live = args.suite == "camera"
    root = args.directory.resolve()
    root.mkdir(
        parents=True,
        exist_ok=True
    )
    groups = [[], [], []]
    baseline = None
    report = {}
    for index, mode in enumerate(ORDERS[args.suite]):
        # 复用 H5.5.3 的 off（关闭进度日志）和 H5.6 的 gpu（CUDA 姿态）校验。
        name = ("off" if live else "gpu") + f"-{index + 1}-mode{mode}"
        prefix = root / name
        signature, rows = collect(
            prefix,
            mode,
            live,
            args.analyze
        )
        if baseline is None:
            baseline = signature
        if signature != baseline:
            raise ValueError(f"{name} engine or fixed detection count mismatch")
        groups[mode].extend(rows)
        report[name] = stats(rows)
        print(
            name,
            report[name]["fps"],
            report[name]["pipeline_ms"]["mean"],
            flush=True
        )
    for mode, rows in enumerate(groups):
        result = stats(rows)
        result["by_hands"] = {
            count: stats([row for row in rows if row["scene_hand_count"] == count])
            for count in sorted({int(row["scene_hand_count"]) for row in rows})
        }
        if live:
            result["branches"] = describe(rows)["branches"]
        report[f"mode{mode}"] = result
    summary = json.dumps(
        report,
        indent=2
    )
    (root / "summary.json").write_text(summary)


if __name__ == "__main__":
    main()
