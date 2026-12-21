"""H5.10.5 分离 OpenCV 读出帧龄与独立 V4L2 采集时间线，按轮次检查帧序号。"""
import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

from analyze_camera_architecture import distribution
from analyze_h5104 import add_timing
from analyze_h553 import check_row
from benchmark_h5105 import BUFFERS, FRAMES, PROBE, WARMUP


def live_log(
    prefix,
    buffers
):
    log = prefix.with_suffix(".log").read_text()
    for marker in (
        "Detector CUDA mode=1", "Pose processing CUDA", "Hand graphs detector=0 pose_batches=0",
        "Pinned results detector=0 pose=0", "Capture FOURCC: MJPG",
        "Actual capture: 1280x720; backend: V4L2", "Source FPS: 30; writer FPS: 30",
        f"Capture buffers: requested={buffers}, actual={buffers}", f"Frames: {FRAMES}"
    ):
        if marker not in log.splitlines():
            raise ValueError(f"{prefix} missing {marker}")
    if "fallback:" in log or "Pose runners=1 " not in log:
        raise ValueError(f"Unexpected mode in {prefix}")
    hashes = re.findall(
        r"(?:engine_sha256: | sha256=)([a-f0-9]{64})",
        log
    )
    if len(hashes) != 3:
        raise ValueError("Missing engine identity")
    return hashes


def probe_timing(
    row,
    previous,
    mode
):
    # 时间戳描述驱动提供的参考时刻，poll 返回还包含线程唤醒延迟。
    before = row["timestamp"]
    ready = row["ready"]
    dequeued = row["dequeued"]
    queued = row["queued"]
    decoded = row["decoded"]
    copied = row["copied"]
    flags = int(row["flags"])
    if (flags & 0xe000) != 0x2000 or (flags & 0x40):
        raise ValueError("Invalid timestamp domain or buffer error")
    if not (0 < before <= ready <= dequeued <= queued and row["start"] <= ready):
        raise ValueError("Invalid dequeue order")
    sequence_step = (int(row["sequence"]) - int(previous["sequence"])) % 2**32
    if not 0 < sequence_step < 2**31:
        raise ValueError("Duplicate or reversed driver sequence")
    result = {
        "sequence_step": sequence_step,
        "bytes": row["bytes"],
        "capture_gap_ms": before - previous["timestamp"],
        "interval_ms": dequeued - previous["dequeued"],
        "poll_ms": ready - row["start"],
        "ready_age_ms": ready - before,
        "dq_ms": dequeued - ready,
        "dq_age_ms": dequeued - before,
        "hold_ms": queued - dequeued
    }
    if mode == "copy":
        if not dequeued <= copied <= queued <= decoded:
            raise ValueError("Copy must precede QBUF and private decode")
        result["copy_ms"] = copied - dequeued
        result["decode_ms"] = decoded - queued
    elif mode == "decode":
        if copied or not dequeued <= decoded <= queued:
            raise ValueError("Decode must finish before QBUF")
        result["decode_ms"] = decoded - dequeued
    elif mode != "raw" or decoded or copied:
        raise ValueError("Unexpected probe mode or timestamps")
    if decoded:
        result["decoded_age_ms"] = decoded - before
    return result


def live_timing(
    row,
    previous
):
    add_timing(
        row,
        previous,
        True
    )
    if "post_read_ms" not in row or "capture_gap_ms" not in row:
        raise ValueError("Missing camera timestamp")
    result = {key: row[key] for key in (
        "capture_gap_ms", "interval_ms", "grab_ms", "retrieve_ms", "read_age_ms",
        "post_read_ms", "prepare_ms", "queue_wait_ms", "pipeline_ms", "completion_age_ms",
        "acquire_ms", "scene_hand_count"
    )}
    # 读出帧龄还包含获取时间戳的微小开销，此处只估算 grab 结束时的帧龄。
    result["grab_age_est_ms"] = row["read_age_ms"] - row["retrieve_ms"]
    return result


def summarize(rows):
    result = {key: distribution(r[key] for r in rows) for key in rows[0]}
    result["fps"] = 1000 / result["interval_ms"]["mean"]
    result["over50"] = sum(r["interval_ms"] > 50 for r in rows)
    result["over100"] = sum(r["interval_ms"] > 100 for r in rows)
    result["capture_over50"] = sum(r["capture_gap_ms"] > 50 for r in rows)
    if "sequence_step" in rows[0]:
        result["sequence_skipped"] = sum(r["sequence_step"] - 1 for r in rows)
    return result


def analyze(root):
    meta = json.loads((root / "metadata.json").read_text())
    buffers = meta.get("probe_buffers")
    order = BUFFERS if not buffers else PROBE[:3] if buffers == 1 else PROBE
    frames = 240 if buffers == 1 else FRAMES
    if meta["order"] != list(order) or meta["frames"] != frames or meta["warmup"] != WARMUP:
        raise ValueError("Unexpected schedule")
    report = {}
    groups = defaultdict(list)
    hashes = None
    sources = set()
    for number, mode in enumerate(order, 1):
        prefix = root / f"run-{number}-{mode}"
        if buffers:
            expected = f"MJPG 1280x720 30 FPS buffers={buffers}"
            if expected not in prefix.with_suffix(".log").read_text().splitlines():
                raise ValueError(f"Bad negotiation in {prefix}")
        else:
            actual = live_log(
                prefix,
                mode
            )
            if hashes is None:
                hashes = actual
            if hashes != actual:
                raise ValueError("Engine changed")
        with prefix.with_suffix(".csv").open() as file:
            raw = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(file)]
        if len(raw) != frames:
            raise ValueError(f"Incomplete run {prefix}")
        samples = []
        for i, row in enumerate(raw):
            if not all(map(math.isfinite, row.values())):
                raise ValueError("Invalid sample")
            if not buffers:
                check_row(
                    row,
                    i + 1,
                    False
                )
            if i < WARMUP:
                continue
            if buffers:
                sources.add(int(row["flags"]) & 0x70000)
                timing = probe_timing(
                    row,
                    raw[i - 1],
                    mode
                )
            else:
                timing = live_timing(
                    row,
                    raw[i - 1]
                )
            if min(timing["interval_ms"], timing["capture_gap_ms"]) <= 0:
                raise ValueError("Nonmonotonic camera timing")
            samples.append(timing)
        groups[mode].extend(samples)
        report[prefix.name] = summarize(samples)
    for mode, samples in groups.items():
        report[str(mode)] = summarize(samples)
    if buffers:
        report["timestamp_source_bits"] = sorted(sources)
    else:
        report["engines"] = hashes
    output = json.dumps(
        report,
        indent=2
    )
    (root / "summary.json").write_text(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory",
        type=Path
    )
    analyze(parser.parse_args().directory)
