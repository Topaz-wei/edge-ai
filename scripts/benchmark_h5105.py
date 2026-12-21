"""H5.10.5 在 H5.8 完整推理与独立 V4L2 采集之间对照采集缓冲和解码时序。"""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from benchmark_h510 import BINARY
from benchmark_h5102 import run_video
from benchmark_h5104 import settings

BUFFERS = (2, 1, 4, 4, 1, 2)
FRAMES = 660
WARMUP = 60
PROBE = ("raw", "decode", "copy", "copy", "decode", "raw")


def configuration(
    prefix,
    buffers
):
    text = settings(
        prefix,
        "h58",
        "camera"
    )
    values = {"capture_buffers": buffers, "max_frames": FRAMES}
    lines = []
    for line in text.splitlines():
        key = line.split(":")[0]
        if key in values:
            line = f"{key}: {values.pop(key)}"
        lines.append(line)
    if values or 'source: "/dev/video8"' not in lines:
        raise ValueError("Check camera template")
    return "\n".join(lines) + "\n"


def capture(
    root,
    probe=None,
    single=False
):
    root.mkdir(parents=True)
    program = probe or BINARY
    digest = hashlib.sha256(program.read_bytes()).hexdigest()
    order = PROBE if probe else BUFFERS
    if single:
        if not probe:
            raise ValueError("Single-buffer diagnostic requires --probe")
        order = PROBE[:3]
    frames = 240 if single else FRAMES
    for index, mode in enumerate(order, 1):
        prefix = root / f"run-{index}-{mode}"
        print(
            prefix.name,
            flush=True
        )
        if hashlib.sha256(program.read_bytes()).hexdigest() != digest:
            raise ValueError("Capture executable changed")
        if probe:
            command = [probe, "/dev/video8", str(frames), mode, "1" if single else "2"]
            with prefix.with_suffix(".csv").open("x") as output, prefix.with_suffix(".log").open("x") as log:
                subprocess.run(
                    command,
                    check=True,
                    stdout=output,
                    stderr=log,
                    timeout=120
                )
        else:
            run_video(
                prefix,
                configuration(
                    prefix,
                    mode
                ),
                "camera"
            )
    metadata = json.dumps(
        {
            "order": order,
            "sha256": digest,
            "frames": frames,
            "warmup": WARMUP,
            "probe_buffers": (1 if single else 2) if probe else None
        },
        indent=2
    )
    (root / "metadata.json").write_text(metadata)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory",
        type=Path
    )
    parser.add_argument(
        "--probe",
        type=Path
    )
    parser.add_argument(
        "--single",
        action="store_true"
    )
    args = parser.parse_args()
    capture(
        args.directory.resolve(),
        args.probe.resolve() if args.probe else None,
        args.single
    )
