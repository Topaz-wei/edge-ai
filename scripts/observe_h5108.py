"""H5.10.8 在单调时钟下记录指定 USB 设备的内核通知，只保存设备动作和时间。"""
import argparse
import socket
import time

from pathlib import Path


def observe(
    path,
    duration
):
    with socket.socket(
        socket.AF_NETLINK,
        socket.SOCK_DGRAM,
        15
    ) as sock, path.open("x") as stream:
        sock.bind((0, 1))
        sock.settimeout(1)
        end = time.monotonic() + duration
        stream.write("time,action,device\n")
        while time.monotonic() < end:
            try:
                data, sender = sock.recvfrom(8192)
            except socket.timeout:
                continue
            now = time.monotonic()
            if sender[0] != 0:
                continue
            first = data.split(b"\0")[0].decode(errors="replace")
            action, _, device = first.partition("@")
            if device.endswith(("/usb1/1-4", "/usb1/1-3", "/usb1/1-3/1-3.3", "/usb1/1-4/1-4:1.0")):
                stream.write(f"{now},{action},{device.split('/')[-1]}\n")
                stream.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "output",
        type=Path
    )
    parser.add_argument(
        "seconds",
        type=int
    )
    args = parser.parse_args()
    observe(
        args.output,
        args.seconds
    )
