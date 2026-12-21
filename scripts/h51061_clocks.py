"""H5.10.6.1 临时调整 Orin GPU 频率上下限，管道关闭、超时或退出时恢复原值。"""
from contextlib import contextmanager
from pathlib import Path
import select
import signal
import sys

GPU = Path("/sys/class/devfreq/17000000.ga10b")
TARGETS = (510000000, 714000000, 930750000)


def limits(device):
    return tuple(int((device / name).read_text()) for name in ("min_freq", "max_freq"))


def apply(
    device,
    bounds
):
    low, high = bounds
    old_low, old_high = limits(device)
    # 先放宽约束，避免切换时下限高于上限。
    changes = [("min_freq", low), ("max_freq", high)]
    if low > old_high:
        changes.reverse()
    for name, value in changes:
        path = device / name
        if int(path.read_text()) != value:
            path.write_text(f"{value}\n")
    if limits(device) != bounds:
        raise RuntimeError("GPU frequency limits did not match request")


@contextmanager
def session(device):
    original = limits(device)
    available = {int(v) for v in (device / "available_frequencies").read_text().split()}

    def set_target(hz):
        if hz and (hz not in TARGETS or hz not in available or not original[0] <= hz <= original[1]):
            raise ValueError(f"Unsupported GPU frequency {hz}")
        apply(
            device,
            (hz, hz) if hz else original
        )

    try:
        yield set_target
    finally:
        apply(
            device,
            original
        )


def terminate(
    signum,
    frame
):
    raise SystemExit(128 + signum)


def serve():
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(
            sig,
            terminate
        )
    with session(GPU) as change:
        while True:
            print(
                *limits(GPU),
                flush=True
            )
            ready, _, _ = select.select(
                [sys.stdin],
                [],
                [],
                120
            )
            if not ready:
                break
            line = sys.stdin.readline(32)
            if not line:
                break
            change(int(line))


if __name__ == "__main__":
    serve()
