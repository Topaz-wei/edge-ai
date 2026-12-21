#!/usr/bin/env python3
"""H5.4 同一可执行文件的四组基线，保存逐帧数据、运行日志和构建身份。"""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "build-shared/tensorrt-yolo/edge_video"
WARMUP = 60
FRAMES = 360
ORDERS = ["ABCD", "DCBA", "BDAC"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_clip(path):
    import cv2
    import numpy as np

    images = ROOT / "tensorrt-rtmdet-hand/datasets/development_set/images"
    cycle = [cv2.imread(str(images / f"DEV{i:04d}.jpg")) for i in range(1, 47)]
    gray = np.full_like(
        cycle[0],
        114
    )
    cycle.extend([gray] * 14)
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"FFV1"),
        30,
        (360, 640)
    )
    if not writer.isOpened():
        raise RuntimeError("FFV1 encoder unavailable")
    for index in range(FRAMES):
        writer.write(cycle[index % len(cycle)])
    writer.release()
    reader = cv2.VideoCapture(str(path))
    for index in range(FRAMES):
        ok, frame = reader.read()
        if not ok or not np.array_equal(
            frame,
            cycle[index % len(cycle)]
        ):
            raise RuntimeError(f"Lossless replay failed at {index}")
    reader.release()


def config(
    directory,
    suite,
    group,
    tag
):
    template = "yolo-video.yaml" if group == "A" else "person-hands-benchmark.yaml"
    lines = (ROOT / "configs" / template).read_text().splitlines()
    output = []
    for line in lines:
        key = line.strip().split(":")[0]
        if key == "display":
            line = "display: 0"
        elif key == "max_frames":
            line = f"max_frames: {FRAMES}"
        elif key == "timing_csv":
            line = f'timing_csv: "{directory / tag}.csv"'
        elif key == "- id":
            line = "  - id: scene"
        elif key in ("engine", "detector", "pose"):
            if group == "B" and key == "pose":
                continue
            line = line.replace(
                '"../',
                f'"{ROOT}/'
            )
        elif group == "B" and key == "type":
            line = "    type: person_hand_boxes"
        elif key == "parallel":
            line = f"    parallel: {int(group == 'D')}"
        elif key == "detector_cuda":
            line = "    detector_cuda: 0"
        elif key == "pose_cuda":
            # 历史基线使用 CPU 姿态预后处理，双检测组不加载姿态。
            if group == "B":
                continue
            line = "    pose_cuda: 0"
        elif key == "progress_log":
            line = "progress_log: 1"
        if suite == "fixed":
            if key.startswith("capture_"):
                continue
            if key == "source":
                line = f'source: "{directory / "cycle.avi"}"'
            if key == "input_stage":
                line = "    input_stage: business"
        output.append(line)
    path = directory / f"{tag}.yaml"
    path.write_text("\n".join(output) + "\n")
    return path


def run(path):
    # 用程序刷新到 stdout 的帧号控制采样区间，排除引擎加载和退出清理。
    monitor = None
    with path.with_suffix(".log").open("x") as log, path.with_suffix(".stats").open("x") as stats:
        with subprocess.Popen(
            [str(BINARY), str(path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True
        ) as process:
            try:
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    if line.startswith(f"Frame {WARMUP}:"):
                        monitor = subprocess.Popen(
                            ["stdbuf", "-oL", "tegrastats", "--interval", "200"],
                            stdout=stats,
                            stderr=subprocess.STDOUT
                        )
                    if line.startswith(f"Frame {FRAMES}:") and monitor:
                        monitor.terminate()
                if process.wait() != 0:
                    raise RuntimeError(f"Failed: {path}")
            finally:
                if monitor:
                    monitor.terminate()
                    monitor.wait()


def git(*args):
    return subprocess.check_output(
        ["git", *args],
        cwd=ROOT
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output",
        type=Path
    )
    directory = parser.parse_args().output.resolve()
    directory.mkdir(
        parents=True,
        exist_ok=False
    )
    clip = directory / "cycle.avi"
    make_clip(clip)
    patch = git("diff", "HEAD")
    for name in git("ls-files", "--others", "--exclude-standard").decode().splitlines():
        if name.startswith(("video-pipeline/", "tensorrt-rtmpose-hand/include/", "configs/")) and name.endswith((".cpp", ".hpp", ".yaml")):
            patch += subprocess.run(
                ["git", "diff", "--no-index", "/dev/null", name],
                cwd=ROOT,
                stdout=subprocess.PIPE
            ).stdout
    (directory / "source.patch").write_bytes(patch)
    metadata = {
        "head": git("rev-parse", "HEAD").decode().strip(),
        "binary": digest(BINARY),
        "clip": digest(clip),
        "patch": digest(directory / "source.patch"),
        "warmup": WARMUP,
        "frames": FRAMES,
        "orders": ORDERS
    }
    (directory / "metadata.json").write_text(json.dumps(
        metadata,
        indent=2
    ))
    for suite in ("fixed", "camera"):
        for number, order in enumerate(ORDERS, 1):
            for group in order:
                tag = f"{suite}-{number}-{group}"
                print(
                    tag,
                    flush=True
                )
                path = config(
                    directory,
                    suite,
                    group,
                    tag
                )
                run(path)


if __name__ == "__main__":
    main()
