"""H5.10.6.1 交叉运行 H5.8 和检测图，记录频率、负载、温度及共享电源轨。"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
from threading import Event, Thread
import time

from benchmark_h510 import BINARY
from benchmark_h5102 import run_video
from benchmark_h5106 import configuration, verify
from h51061_clocks import GPU, TARGETS, limits


def schedule(locked):
    modes = ("parallel", "parallelgraph")
    first = []
    for i, hz in enumerate(TARGETS if locked else (0,)):
        for mode in modes[::1 if i % 2 == 0 else -1]:
            first.append((hz, mode))
    return first + first[::-1]


def sample(
    jetson,
    stop,
    rows
):
    previous = None
    while not stop.wait(0.05):
        stats = list(map(int, Path("/proc/stat").read_text().splitlines()[0].split()[1:9]))
        total = sum(stats)
        idle = sum(stats[3:5])
        if previous and total > previous[0]:
            power = jetson.power
            rows.append({
                "time": time.monotonic(),
                "hz": int((GPU / "cur_freq").read_text()),
                "gpu_pct": int((GPU / "device/load").read_text()) / 10,
                "cpu_pct": 100 * (1 - (idle - previous[1]) / (total - previous[0])),
                "temp_c": int(Path("/sys/class/thermal/thermal_zone1/temp").read_text()) / 1000,
                "gpu_soc_w": power["rail"]["VDD_GPU_SOC"]["power"] / 1000,
                "total_w": power["tot"]["power"] / 1000
            })
        previous = total, idle


def capture(
    root,
    jetson,
    helper,
    original
):
    binary = hashlib.sha256(BINARY.read_bytes()).hexdigest()
    for i, (hz, mode) in enumerate(schedule(bool(helper)), 1):
        for suite, label in (("fixed", "gpu"), ("camera", "off")):
            prefix = root / f"{label}-{i}-{hz}-{mode}"
            print(
                prefix.name,
                flush=True
            )
            expected = (hz, hz) if hz else original
            if helper:
                print(
                    hz,
                    file=helper.stdin,
                    flush=True
                )
                if tuple(map(int, helper.stdout.readline().split())) != expected:
                    raise RuntimeError("Clock helper failed")
                time.sleep(0.3)
            if limits(GPU) != expected or hashlib.sha256(BINARY.read_bytes()).hexdigest() != binary:
                raise RuntimeError("Clock limits or binary changed")
            config = configuration(
                prefix,
                mode,
                suite
            )
            samples = []
            stop = Event()
            monitor = Thread(
                target=sample,
                args=(jetson, stop, samples)
            )
            monitor.start()
            try:
                run_video(
                    prefix,
                    config,
                    suite
                )
                end = time.monotonic() + (prefix.with_suffix(".csv").stat().st_mtime - time.time())
            finally:
                stop.set()
                monitor.join()
            with prefix.with_suffix(".samples.csv").open("x") as out:
                writer = csv.DictWriter(
                    out,
                    fieldnames=samples[0].keys()
                )
                writer.writeheader()
                writer.writerows(samples)
            if limits(GPU) != expected:
                raise RuntimeError("Clock limits changed during test")
            meta = {
                "binary": binary,
                "engines": verify(
                    prefix,
                    mode
                ),
                "power_period": jetson.interval,
                "limits": expected,
                "csv_end": end
            }
            prefix.with_suffix(".json").write_text(json.dumps(meta))


def main():
    from jtop import jtop
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "root",
        type=Path
    )
    parser.add_argument(
        "--locked",
        action="store_true"
    )
    parser.add_argument(
        "--gui",
        action="store_true"
    )
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True)
    original = limits(GPU)
    (root / "original.txt").write_text(str(original))
    helper = None
    try:
        if args.locked:
            script = Path(__file__).resolve().with_name("h51061_clocks.py")
            command = ["pkexec", "--disable-internal-agent"] if args.gui else ["sudo"]
            helper = subprocess.Popen(
                command + ["/usr/bin/python3", "-I", script],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True
            )
            if tuple(map(int, helper.stdout.readline().split())) != original:
                raise RuntimeError("Clock helper authentication or initialization failed")
        with jtop(interval=0.2) as jetson:
            capture(
                root,
                jetson,
                helper,
                original
            )
    finally:
        if helper:
            helper.stdin.close()
            helper.wait()
        restored = limits(GPU)
        (root / "after.txt").write_text(str(restored))
        if original != restored:
            raise RuntimeError(f"Check GPU frequency limits immediately: {restored}")


if __name__ == "__main__":
    main()
