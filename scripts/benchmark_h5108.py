"""H5.10.8 隔离裸采集、持续回放和真实推理，同步记录主线程调度计数与观察线程唤醒间隔。"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import time

from benchmark_h510 import BINARY
from benchmark_h5106 import configuration, verify
from benchmark_h5107 import MODE

PROBE = BINARY.parent / "video-pipeline/benchmark_v4l2"
COUNTS = {"raw": 5460, "fixed": 14400, "camera": 5460}


def capture(
    root,
    suite
):
    root.mkdir(parents=True)
    prefix = root / suite
    frames = COUNTS[suite]
    program = PROBE if suite == "raw" else BINARY
    meta = {"sha256": hashlib.sha256(program.read_bytes()).hexdigest(), "frames": frames}
    if suite == "raw":
        command = [program, "/dev/video8", str(frames), "raw", "2"]
    else:
        text = configuration(
            prefix,
            MODE,
            suite
        )
        if suite == "fixed":
            source = Path("outputs/h54-20261217/cycle.avi").resolve()
            repeated = root / "repeat.mkv"
            subprocess.run(
                ["ffmpeg", "-v", "error", "-stream_loop", "39", "-i", source, "-c", "copy", repeated],
                check=True
            )
            text = text.replace(
                str(source),
                str(repeated)
            )
        path = prefix.with_suffix(".yaml")
        path.write_text(text.replace(
            "max_frames: 360" if suite == "fixed" else "max_frames: 960",
            f"max_frames: {frames}"
        ))
        command = [program, path]
    samples = []
    with prefix.with_suffix(".log").open("x") as log, (root / "probe.csv").open("x") as raw:
        with subprocess.Popen(
            command,
            stdout=raw if suite == "raw" else log,
            stderr=log
        ) as child:
            status = Path(f"/proc/{child.pid}/schedstat")
            before = time.monotonic()
            while child.poll() is None:
                time.sleep(0.005)
                try:
                    cpu, wait, switches = status.read_text().split()
                except (FileNotFoundError, ProcessLookupError):
                    break
                now = time.monotonic()
                samples.append((now, (now - before) * 1000, cpu, wait, switches))
                before = now
            if child.wait():
                raise RuntimeError("Capture failed")
    with (root / "schedule.csv").open("x") as out:
        writer = csv.writer(out)
        writer.writerow(["time", "gap_ms", "cpu_ns", "wait_ns", "switches"])
        writer.writerows(samples)
    if suite != "raw":
        meta["engines"] = verify(
            prefix,
            MODE
        )
    (root / "meta.json").write_text(json.dumps(meta))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "root",
        type=Path
    )
    parser.add_argument(
        "suite",
        choices=COUNTS
    )
    args = parser.parse_args()
    capture(
        args.root.resolve(),
        args.suite
    )
