"""H5.10.8.4 验证直连拓扑后连续执行裸采集和检测图推理，同步监听 USB 通知。"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from analyze_h5108 import analyze, disconnects
from benchmark_h5108 import capture


def camera():
    node = Path("/sys/class/video4linux/video8")
    device = (node / "device").resolve(strict=True)
    if device.parent.name != "1-3" or "F1080P" not in (node / "name").read_text():
        raise ValueError(f"Unexpected camera {device}")
    return str(device)


def run(root):
    deadline = time.monotonic() + 600
    while True:
        try:
            topology = camera()
            time.sleep(2)
            if camera() == topology:
                break
        except (FileNotFoundError, ValueError):
            if time.monotonic() >= deadline:
                raise TimeoutError("Direct camera was not detected")
            time.sleep(1)
    root.mkdir(parents=True)
    listener = Path(__file__).with_name("observe_h5108.py")
    events = root / "usb.csv"
    with subprocess.Popen([sys.executable, listener, events, "600"]) as observer:
        try:
            # 重新插拔会恢复相机出厂格式，先由完整流水线协商，再由只读格式探针复核。
            for suite in ("camera", "raw"):
                path = root / suite
                topology = camera()
                print(
                    suite,
                    topology,
                    flush=True
                )
                if suite == "raw":
                    subprocess.run(
                        [
                            "v4l2-ctl", "-d", "/dev/video8",
                            "--set-fmt-video=width=1280,height=720,pixelformat=MJPG", "--set-parm=30"
                        ],
                        check=True
                    )
                start = time.monotonic()
                capture(
                    path,
                    suite
                )
                if observer.poll() is not None or topology != camera():
                    raise RuntimeError("Check observer or topology")
                report = analyze(
                    path,
                    suite,
                    disconnects(events)
                )
                report["camera"] = topology
                report["start_s"] = start
                (path / "report.json").write_text(json.dumps(
                    report,
                    indent=2
                ))
        finally:
            observer.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "root",
        type=Path
    )
    run(parser.parse_args().root.resolve())
