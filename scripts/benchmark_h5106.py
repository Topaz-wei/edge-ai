"""H5.10.6 在 H5.8 上交叉切换同帧并发和检测图，采集回放、时间线和摄像头数据。"""
import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path
from threading import Event, Thread
from time import monotonic

from benchmark_h510 import BINARY, settings
from benchmark_h5102 import run_video

# 首位表示串行或并发，后缀表示检测图，YOLO 图始终开启。
MODES = {"serial": (0, 0), "serialgraph": (0, 1), "parallel": (1, 0), "parallelgraph": (1, 1)}
ORDER = {
    "trace": (0, 2, 3, 1, 1, 3, 2, 0),
    "fixed": (0, 2, 3, 1, 2, 1, 0, 3, 1, 3, 2, 0, 3, 0, 1, 2),
    "host": (2, 3, 3, 2),
    "camera": (2, 3, 3, 2)
}
FREQUENCY = Path("/sys/class/devfreq/17000000.ga10b/cur_freq")


def configuration(
    prefix,
    mode,
    suite
):
    parallel, graph = MODES[mode]
    template = settings(
        prefix,
        "h58",
        suite
    )
    lines = []
    for line in template.splitlines():
        key = line.strip().split(":")[0]
        if key in ("pose_fixed_batches", "detector_pinned", "pose_pinned", "pose_affine_cuda"):
            continue
        if key == "parallel":
            line = f"    parallel: {parallel}"
        if key == "detector_graph":
            line = f"    detector_graph: {graph}"
        lines.append(line)
    return "\n".join(lines) + "\n"


def verify(
    prefix,
    mode
):
    parallel, graph = MODES[mode]
    lines = prefix.with_suffix(".yaml").read_text().splitlines()
    for field in (
        f"parallel: {parallel}", f"detector_graph: {graph}", "pose_graph: 0",
        "graph: 1", "pose_cuda: 1", "detector_cuda: 1"
    ):
        if lines.count("    " + field) != 1:
            raise ValueError(f"Unexpected {field} in {prefix}")
    log = prefix.with_suffix(".log").read_text()
    for marker in (
        f"Hand graphs detector={graph} pose_batches=0", "Detector CUDA mode=1",
        "Pinned results detector=0 pose=0", "Pose processing CUDA", "Pose affine CPU"
    ):
        if marker not in log.splitlines():
            raise ValueError(f"Missing {marker} in {prefix}")
    if "fallback:" in log or "Pose runners=1 " not in log:
        raise ValueError(f"Unexpected backend in {prefix}")
    hashes = re.findall(
        r"(?:engine_sha256: | sha256=)([a-f0-9]{64})",
        log
    )
    if len(hashes) != 3:
        raise ValueError("Missing engine identity")
    return hashes


def frequencies(
    samples,
    stop
):
    # 只读频率，不调整功耗或锁频。记录进程区间，包含初始化，不用作逐内核指标。
    if not FREQUENCY.is_file():
        return
    while not stop.wait(0.05):
        try:
            samples.append((monotonic(), int(FREQUENCY.read_text())))
        except OSError:
            return


def profile_host(
    prefix,
    text
):
    # 仅启用 NVTX，避开 CUDA Graph 逐节点跟踪对主机提交的影响。
    path = prefix.with_suffix(".yaml")
    path.write_text(text)
    command = [
        "nsys", "profile", "--trace=nvtx", "--sample=none", "--cpuctxsw=none",
        "--export=sqlite", "-o", prefix, BINARY, path
    ]
    with prefix.with_suffix(".log").open("x") as log:
        subprocess.run(
            command,
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT
        )


def capture(
    root,
    suite
):
    root.mkdir(parents=True)
    binary = hashlib.sha256(BINARY.read_bytes()).hexdigest()
    expected = None
    for index, slot in enumerate(ORDER[suite], 1):
        mode = list(MODES)[slot]
        name = "off" if suite == "camera" else "gpu"
        prefix = root / f"{name}-{index}-{mode}"
        print(
            prefix.name,
            flush=True
        )
        stop = Event()
        samples = []
        monitor = Thread(
            target=frequencies,
            args=(samples, stop)
        )
        monitor.start()
        try:
            text = configuration(
                prefix,
                mode,
                suite
            )
            if suite == "host":
                profile_host(
                    prefix,
                    text
                )
            else:
                run_video(
                    prefix,
                    text,
                    suite
                )
        finally:
            stop.set()
            monitor.join()
            data = "".join(f"{stamp:.6f},{hz}\n" for stamp, hz in samples)
            prefix.with_suffix(".freq.csv").write_text("monotonic_s,hz\n" + data)
        hashes = verify(
            prefix,
            mode
        )
        if expected is None:
            expected = hashes
        if hashes != expected or hashlib.sha256(BINARY.read_bytes()).hexdigest() != binary:
            raise ValueError("Engine or executable changed")
    text = json.dumps(
        {"binary": binary, "engines": expected, "suite": suite, "order": ORDER[suite]},
        indent=2
    )
    (root / "metadata.json").write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "suite",
        choices=ORDER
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
