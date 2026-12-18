#!/usr/bin/env python3
"""从 Nsight Systems SQLite 逐帧核对检测器的主机区间与 GPU 内核交集。"""
import argparse
import csv
import json
import sqlite3
from collections import Counter
from pathlib import Path

from analyze_camera_architecture import distribution, long_interval, validate_read_timing


def merged(intervals):
    result = []
    for start, end in sorted(intervals):
        if end <= start:
            raise ValueError("Invalid trace interval")
        if not result or start > result[-1][1]:
            result.append((start, end))
        elif end > result[-1][1]:
            result[-1] = (result[-1][0], end)
    return result


def duration(intervals):
    return sum(end - start for start, end in merged(intervals))


def overlap(
    left,
    right
):
    # 用区间并集扣除空洞和同一分支内部重叠，仅保留两个分支同时运行的时间。
    return duration(left) + duration(right) - duration(left + right)


def ranges(
    db,
    label
):
    return db.execute(
        "SELECT start,end,globalTid FROM NVTX_EVENTS WHERE text=? ORDER BY start",
        (label,)
    ).fetchall()


def stream(
    db,
    size,
    first,
    count
):
    rows = db.execute(
        """SELECT streamId,count(*) FROM CUPTI_ACTIVITY_KIND_MEMCPY
        WHERE start>=? AND copyKind=1 AND bytes=? GROUP BY streamId""",
        (first, size)
    ).fetchall()
    if len(rows) != 1 or rows[0][1] != count:
        raise ValueError(f"Unexpected H2D records for {size} bytes")
    return rows[0][0]


def analyze(
    path,
    warmup,
    parallel,
    auxiliary
):
    db = sqlite3.connect(
        path.resolve().as_uri() + "?mode=ro",
        uri=True
    )
    frames = ranges(
        db,
        "Scene Detectors"
    )
    labels = ["YOLO Frame", "RTMDet Inference"]
    if parallel:
        labels.extend(["YOLO Dispatch", "YOLO Join"])
    marks = {label: ranges(
        db,
        label
    ) for label in labels}
    with path.with_suffix(".csv").open() as file:
        rows = list(csv.DictReader(file))
    if not 0 <= warmup < len(frames) or len(rows) != len(frames):
        raise ValueError("CSV / NVTX frame mismatch")
    if any(len(events) != len(frames) for events in marks.values()):
        raise ValueError("Missing NVTX ranges")
    person = stream(
        db,
        360 * 640 * 3,
        frames[0][0],
        len(frames)
    )
    hand = stream(
        db,
        320 * 320 * 3 * 4,
        frames[0][0],
        len(frames)
    )
    if person == hand:
        raise ValueError("Expected independent detector streams")
    kernels = iter(db.execute(
        """SELECT start,end,streamId,value FROM CUPTI_ACTIVITY_KIND_KERNEL
        JOIN StringIds ON shortName=id ORDER BY start"""
    ))
    event = next(
        kernels,
        None
    )
    samples = []
    workers = set()
    extra = set()
    for i, (start, end, tid) in enumerate(frames):
        if i < warmup:
            continue
        y0, y1, worker = marks["YOLO Frame"][i]
        h0, h1, caller = marks["RTMDet Inference"][i]
        if caller != tid or (worker != tid) != parallel:
            raise ValueError("Unexpected thread ownership")
        if any(not start <= events[i][0] < events[i][1] <= end for events in marks.values()):
            raise ValueError("NVTX ranges cross a frame boundary")
        workers.add(worker)
        yolo = []
        detector = []
        aux_names = Counter()
        while event and event[0] < end:
            a, b, sid, name = event
            event = next(
                kernels,
                None
            )
            if a < start:
                if b > start:
                    raise ValueError("Kernel crosses detector frame start")
                continue
            if sid == person:
                if not y0 <= a < b <= y1:
                    raise ValueError("YOLO kernel outside submission/wait range")
                yolo.append((a, b))
            else:
                if not h0 <= a < b <= h1:
                    raise ValueError("Unattributed detector kernel")
                if sid != hand:
                    # 先从串行的 RTMDet 区间学习辅助内核名称与次数，再核对并发组。
                    aux_names[name] += 1
                    extra.add(sid)
                detector.append((a, b))
        if auxiliary is None:
            auxiliary = aux_names
        if not yolo or not detector or auxiliary != aux_names:
            raise ValueError(f"Kernel attribution failed on frame {i + 1}")
        gpu_overlap = overlap(
            yolo,
            detector
        )
        host_overlap = overlap(
            [(y0, y1)],
            [(h0, h1)]
        )
        sample = {
            "frame": i + 1,
            "hands": int(float(rows[i]["scene_hand_count"])),
            "yolo_kernels": len(yolo),
            "det_kernels": len(detector),
            "yolo_gpu_ms": duration(yolo) / 1e6,
            "det_gpu_ms": duration(detector) / 1e6,
            "gpu_overlap_ms": gpu_overlap / 1e6,
            "host_overlap_ms": host_overlap / 1e6,
            "detectors_wall_ms": (end - start) / 1e6,
            "gpu_union_ms": duration(yolo + detector) / 1e6
        }
        if parallel:
            dispatch = marks["YOLO Dispatch"][i]
            join = marks["YOLO Join"][i]
            sample["dispatch_ms"] = (dispatch[1] - dispatch[0]) / 1e6
            sample["worker_delay_ms"] = (y0 - dispatch[0]) / 1e6
            sample["join_ms"] = (join[1] - join[0]) / 1e6
        samples.append(sample)
    db.close()
    with path.with_suffix(".overlap.csv").open("w") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(samples[0])
        )
        writer.writeheader()
        writer.writerows(samples)
    summary = {
        "yolo_stream": person,
        "det_stream": hand,
        "extra_streams": sorted(extra),
        "worker_count": len(workers),
        "frames_with_overlap": sum(row["gpu_overlap_ms"] > 0 for row in samples),
        "metrics": {key: distribution(row[key] for row in samples) for key in samples[0] if key != "frame"}
    }
    for branch in ("det", "yolo"):
        total = sum(row[branch + "_gpu_ms"] for row in samples)
        summary[branch + "_fraction"] = sum(row["gpu_overlap_ms"] for row in samples) / total
    return summary, auxiliary, [row["hands"] for row in samples]


def benchmark(
    directory,
    warmup,
    camera=False
):
    # 非跟踪运行独立统计，防止将分析器开销带入吞吐对照。
    result = {}
    reference = None
    orders = ("camera-1", "camera-2", "camera-3") if camera else ("CDE", "DEC", "ECD")
    groups = "CE" if camera else "CDE"
    for group in groups:
        tails = []
        pooled = []
        rates = []
        for order in orders:
            path = directory / f"{order}-{group}.csv"
            with path.open() as file:
                rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(file)]
            if len(rows) != 360 or not 0 < warmup < len(rows):
                raise ValueError(f"Bad frame count: {path}")
            log = path.with_suffix(".log").read_text()
            checks = ["Frames: 360", "Source FPS: 30; writer FPS: 30"]
            if camera:
                checks.extend(["Capture FOURCC: MJPG", "Actual capture: 1280x720; backend: V4L2",
                               "Capture buffers: requested=2, actual=2"])
            else:
                checks.extend(["Capture FOURCC: FFV1", "Actual capture: 360x640; backend: FFMPEG"])
            for text in checks:
                if text not in log.splitlines():
                    raise ValueError(f"Incomplete run: {path}")
            counts = []
            for index, row in enumerate(rows):
                validate_read_timing(row)
                if row["frame"] != index + 1 or row["draw_ms"] + row["encode_ms"] + row["display_ms"]:
                    raise ValueError(f"Unexpected frame: {path}")
                if index >= warmup:
                    row["interval_ms"] = row["end_ms"] - rows[index - 1]["end_ms"]
                    if row["interval_ms"] > 50:
                        detail = long_interval(
                            rows[index - 1],
                            row
                        )
                        detail["run"] = path.stem
                        tails.append(detail)
                    counts.append((row["scene_hand_count"], row["scene_person_count"]))
            if not camera and reference is not None and counts != reference:
                raise ValueError(f"Different detection counts: {path}")
            reference = counts
            elapsed = rows[-1]["end_ms"] - rows[warmup - 1]["end_ms"]
            rates.append(1000 * len(counts) / elapsed)
            pooled.extend(rows[warmup:])
        metrics = {}
        for key in ("interval_ms", "pipeline_ms", "scene_yolo_ms", "scene_rtmdet_ms", "scene_rtmpose_ms"):
            metrics[key] = distribution(row[key] for row in pooled)
        if camera:
            metrics["age_ms"] = distribution(r["completion_age_ms"] for r in pooled if r["completion_age_ms"] >= 0)
        result[group] = {
            "intervals_over_50ms": tails,
            "hands": dict(Counter(int(r["scene_hand_count"]) for r in pooled)),
            "fps": 1000 / metrics["interval_ms"]["mean"],
            "round_fps": rates,
            "metrics": metrics
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory",
        type=Path
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=60
    )
    args = parser.parse_args()
    result = {}
    auxiliary = None
    reference = None
    groups = ["C"]
    for label in ("D", "E"):
        if (args.directory / f"{label}.sqlite").is_file():
            groups.append(label)
    if len(groups) < 2:
        parser.error("Need a serial C trace and at least one parallel D or E trace")
    for group in groups:
        result[group], auxiliary, counts = analyze(
            args.directory / f"{group}.sqlite",
            args.warmup,
            group != "C",
            auxiliary
        )
        if reference is not None and counts != reference:
            raise ValueError("Hand counts differ")
        reference = counts
    result["auxiliary"] = auxiliary
    if any(args.directory.glob("CDE-*.csv")):
        result["benchmark"] = benchmark(
            args.directory,
            args.warmup
        )
    if any(args.directory.glob("camera-*.csv")):
        result["camera"] = benchmark(
            args.directory,
            args.warmup,
            camera=True
        )
    print(json.dumps(
        result,
        indent=2
    ))


if __name__ == "__main__":
    main()
