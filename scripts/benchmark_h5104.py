"""H5.10.4 按正反序运行三种同帧方案，分别验证摄像头帧龄与固定回放性能。"""
import argparse
import hashlib
import json
import re
from pathlib import Path

from benchmark_h510 import BINARY
from benchmark_h5102 import run_video
from benchmark_h59 import config

MODES = {"h56": (0, 0), "h58": (1, 0), "h58graph": (1, 1)}
ORDER = (*MODES, *reversed(MODES))
WARMUP = 60
FRAMES = {"camera": 3660, "fixed": 360}


def settings(
    prefix,
    mode,
    suite
):
    detector, graph = MODES[mode]
    template = config(
        prefix,
        detector,
        suite == "camera"
    )
    lines = []
    for line in template.splitlines():
        key = line.strip().split(":")[0]
        if key in ("pose_fixed_batches", "pose_pinned", "detector_pinned", "pose_affine_cuda"):
            continue
        if key == "max_frames":
            line = f"max_frames: {FRAMES[suite]}"
        if key == "detector_graph":
            line = f"    detector_graph: {graph}"
        lines.append(line)
    return "\n".join(lines) + "\n"


def verify(
    prefix,
    mode,
    suite
):
    log = prefix.with_suffix(".log").read_text()
    detector, graph = MODES[mode]
    markers = [
        f"Frames: {FRAMES[suite]}",
        f"Detector CUDA mode={detector}",
        f"Hand graphs detector={graph} pose_batches=0",
        "Pinned results detector=0 pose=0",
        "Pose processing CUDA",
        "Pose affine CPU",
        "Source FPS: 30; writer FPS: 30"
    ]
    if suite == "camera":
        markers.extend([
            "Capture buffers: requested=2, actual=2",
            "Capture FOURCC: MJPG",
            "Actual capture: 1280x720; backend: V4L2"
        ])
    else:
        markers.append("Capture FOURCC: FFV1")
    for marker in markers:
        if marker not in log.splitlines():
            raise ValueError(f"{prefix} missing {marker}")
    if "fallback:" in log or "Pose runners=1 " not in log:
        raise ValueError(f"Unexpected runtime mode in {prefix}")
    hashes = re.findall(
        r"(?:engine_sha256: | sha256=)([a-f0-9]{64})",
        log
    )
    if len(hashes) != 3:
        raise ValueError(f"Incomplete hashes in {prefix}")
    return hashes


def capture(
    root,
    suite
):
    root.mkdir(parents=True)
    binary_hash = hashlib.sha256(BINARY.read_bytes()).hexdigest()
    expected = None
    for number, mode in enumerate(ORDER, 1):
        prefix = root / f"gpu-{number}-{mode}"
        print(
            prefix.name,
            flush=True
        )
        run_video(
            prefix,
            settings(
                prefix,
                mode,
                suite
            ),
            suite
        )
        hashes = verify(
            prefix,
            mode,
            suite
        )
        if expected is None:
            expected = hashes
        if expected != hashes or binary_hash != hashlib.sha256(BINARY.read_bytes()).hexdigest():
            raise ValueError("Binary or engine changed")
    metadata = {"binary": binary_hash, "engines": expected, "suite": suite, "order": ORDER}
    text = json.dumps(
        metadata,
        indent=2
    )
    (root / "metadata.json").write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "suite",
        choices=FRAMES
    )
    parser.add_argument(
        "directory",
        type=Path
    )
    args = parser.parse_args()
    capture(
        args.directory.resolve(),
        args.suite
    )
