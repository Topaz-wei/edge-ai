"""H5.10.8 独立采集 CUDA Graph、NVTX 与 USB 解绑通知，避免跟踪开销混入基线。"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

from benchmark_h5108 import BINARY, MODE, configuration, verify
from observe_h5108 import observe

FRAMES = 2760


def trace(root):
    root.mkdir(parents=True)
    prefix = root / "trace"
    text = configuration(
        prefix,
        MODE,
        "camera"
    )
    path = prefix.with_suffix(".yaml")
    path.write_text(text.replace(
        "max_frames: 960",
        f"max_frames: {FRAMES}"
    ))
    with ThreadPoolExecutor(max_workers=1) as executor:
        listener = executor.submit(
            observe,
            root / "usb.csv",
            112
        )
        with prefix.with_suffix(".log").open("x") as log:
            subprocess.run(
                [
                    "nsys", "profile", "--trace=cuda,nvtx", "--cuda-graph-trace=graph",
                    "--sample=none", "--cpuctxsw=none", "--export=sqlite", "-o", prefix, BINARY, path
                ],
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT
            )
        listener.result()
    verify(
        prefix,
        MODE
    )


if __name__ == "__main__":
    trace(Path(sys.argv[1]).resolve())
