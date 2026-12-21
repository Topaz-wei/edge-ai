"""H5.10.7 单次启动 edge_video，采集开启检测图的真实摄像头长测和进程驻留内存。"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from benchmark_h510 import BINARY
from benchmark_h5106 import configuration, verify
from h51061_clocks import GPU, limits

FRAMES = 18060
MODE = "parallelgraph"


def capture(root):
    from jtop import jtop
    root.mkdir(parents=True)
    prefix = root / "continuous"
    config = configuration(
        prefix,
        MODE,
        "camera"
    )
    if config.count("max_frames: 960") != 1:
        raise ValueError("Unexpected frame limit")
    path = prefix.with_suffix(".yaml")
    path.write_text(config.replace(
        "max_frames: 960",
        f"max_frames: {FRAMES}"
    ))
    meta = {
        "binary": hashlib.sha256(BINARY.read_bytes()).hexdigest(),
        "limits": limits(GPU),
        "governor": (GPU / "governor").read_text().strip()
    }
    with jtop(interval=0.2) as jetson, prefix.with_suffix(".log").open("x") as log, (root / "system.csv").open("x") as stream:
        meta["period"] = jetson.interval
        writer = csv.writer(stream)
        writer.writerow(["time", "mhz", "gpu_pct", "temp_c", "gpu_soc_w", "rss_mib"])
        with subprocess.Popen(
            [BINARY, path],
            stdout=log,
            stderr=subprocess.STDOUT
        ) as child:
            meta["pid"] = child.pid
            status = Path(f"/proc/{child.pid}/statm")
            try:
                while child.poll() is None:
                    rss = int(status.read_text().split()[1])
                    writer.writerow([
                        time.monotonic(),
                        int((GPU / "cur_freq").read_text()) / 1e6,
                        int((GPU / "device/load").read_text()) / 10,
                        int(Path("/sys/class/thermal/thermal_zone1/temp").read_text()) / 1000,
                        jetson.power["rail"]["VDD_GPU_SOC"]["power"] / 1000,
                        rss * os.sysconf("SC_PAGE_SIZE") / 1048576
                    ])
                    stream.flush()
                    time.sleep(0.2)
            finally:
                if child.poll() is None:
                    child.terminate()
            if child.wait():
                raise RuntimeError("edge_video failed")
    meta["engines"] = verify(
        prefix,
        MODE
    )
    meta["after"] = limits(GPU)
    (root / "meta.json").write_text(json.dumps(meta))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "root",
        type=Path
    )
    capture(parser.parse_args().root.resolve())
