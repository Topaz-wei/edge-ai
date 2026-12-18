#!/usr/bin/env python3
"""H5.5.1/2 核对同帧汇合顺序、三个模型的输入流及无跟踪性能。"""
import argparse
from bisect import bisect_left
import csv
import json
import sqlite3
from pathlib import Path

from analyze_camera_architecture import distribution, validate_read_timing
from analyze_h55 import overlap, ranges, stream


def trace(
    path,
    shared
):
    with path.with_suffix(".csv").open() as file:
        rows = list(csv.DictReader(file))
    db = sqlite3.connect(
        path.resolve().as_uri() + "?mode=ro",
        uri=True
    )
    labels = ["Scene Branches", "Hand Branch", "YOLO Frame", "YOLO Join", "Scene Fusion", "RTMDet Inference"]
    marks = {}
    for label in labels:
        marks[label] = ranges(
            db,
            label
        )
        if len(marks[label]) != len(rows):
            raise ValueError(f"Incomplete {label} trace")
    poses = ranges(
        db,
        "RTMPose Inference"
    )
    downstream = ranges(
        db,
        "Scene Downstream"
    )
    count = len(rows)
    if count != 120 or len(downstream) != count or not poses:
        raise ValueError("Expected 120 frames with pose activity")
    first = marks["Scene Branches"][0][0]
    person = stream(
        db,
        360 * 640 * 3,
        first,
        count
    )
    detector = stream(
        db,
        320 * 320 * 3 * 4,
        first,
        count
    )
    # 逐个姿态调用检查输入拷贝。排除 TensorRT 自身的小型元数据传输。
    copies = db.execute(
        """SELECT start,end,streamId,bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY
        WHERE start>=? AND copyKind=1 AND bytes IN (?,?,?,?) ORDER BY start""",
        (first, *[n * 3 * 256 * 256 * 4 for n in range(1, 5)])
    ).fetchall()
    if len(copies) != len(poses):
        raise ValueError("Unexpected pose input count")
    pose_stream = copies[0][2]
    if person in (detector, pose_stream) or (pose_stream == detector) != shared:
        raise ValueError("Unexpected stream ownership")
    # 同流模式下按姿态 NVTX 窗口区分 RTMDet 和 RTMPose 的主流内核。
    kernels = db.execute(
        """SELECT start,end,streamId FROM CUPTI_ACTIVITY_KIND_KERNEL
        WHERE start>=? ORDER BY start""",
        (first,)
    ).fetchall()
    starts = [row[0] for row in kernels]
    pose_overlap = []
    join_ms = []
    pose_index = 0
    pose_frames = 0
    early_starts = 0
    for i, row in enumerate(rows):
        frame, hand, yolo, join, fusion, det = [marks[label][i] for label in labels]
        if not (frame[0] <= hand[0] <= det[0] < det[1] <= hand[1] <= join[0] <= join[1]
                <= fusion[0] < fusion[1] <= frame[1] and frame[0] <= yolo[0] < yolo[1] <= join[1]):
            raise ValueError(f"Invalid branch order at frame {i + 1}")
        if not det[1] <= downstream[i][0] <= downstream[i][1] <= hand[1]:
            raise ValueError(f"Invalid downstream order at frame {i + 1}")
        hands = int(float(row["scene_hand_count"]))
        if int(float(row["scene_pose_batches"])) != (hands + 3) // 4:
            raise ValueError("Unexpected batch count")
        if i >= 60:
            join_ms.append((join[1] - join[0]) / 1e6)
            pose_frames += int(hands > 0)
            early_starts += int(hands > 0 and downstream[i][0] < yolo[1])
        for offset in range(0, hands, 4):
            start, end, tid = poses[pose_index]
            a, b, sid, size = copies[pose_index]
            batch = min(4, hands - offset)
            if not (det[1] <= start <= a < b <= end <= hand[1] and tid == hand[2]
                    and sid == pose_stream and size == batch * 3 * 256 * 256 * 4):
                raise ValueError(f"Invalid pose dependency at frame {i + 1}")
            if i >= 60:
                window = kernels[bisect_left(starts, frame[0]):bisect_left(starts, frame[1])]
                person_gpu = [(x, y) for x, y, stream_id in window if stream_id == person]
                pose_gpu = [(x, y) for x, y, stream_id in window
                            if stream_id == pose_stream and start <= x < y <= end]
                if not person_gpu or not pose_gpu:
                    raise ValueError("Missing kernel records")
                joint = overlap(
                    person_gpu,
                    pose_gpu
                )
                pose_overlap.append(joint / 1e6)
            pose_index += 1
    db.close()
    if pose_index != len(poses):
        raise ValueError("Unmatched poses")
    return {
        "streams": [person, detector, pose_stream],
        "frames": count,
        "steady_pose_frames": pose_frames,
        "downstream_before_yolo_return": early_starts,
        "overlapping_pose_batches": sum(t > 0 for t in pose_overlap),
        "pose_overlap_ms": distribution(pose_overlap),
        "steady_join_ms": distribution(join_ms)
    }


def benchmark(root):
    results = {}
    reference = None
    for group in "ELS":
        rows = []
        rates = []
        tails = []
        for order in ("ELS", "LSE", "SEL"):
            tag = f"{order}-{group}"
            log = (root / f"{tag}.log").read_text().splitlines()
            expected = ["Frames: 360", "Capture FOURCC: FFV1", "Actual capture: 360x640; backend: FFMPEG"]
            if not all(item in log for item in expected):
                raise ValueError(f"Invalid log: {tag}")
            with (root / f"{tag}.csv").open() as file:
                run = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(file)]
            if len(run) != 360:
                raise ValueError(f"Incomplete run: {tag}")
            counts = []
            for i, row in enumerate(run):
                validate_read_timing(row)
                if row["frame"] != i + 1 or row["draw_ms"] + row["encode_ms"] + row["display_ms"]:
                    raise ValueError(f"Invalid frame: {tag}")
                counts.append((row["scene_person_count"], row["scene_hand_count"], row["scene_pose_batches"]))
                if i >= 60:
                    row["interval_ms"] = row["end_ms"] - run[i - 1]["end_ms"]
                    if row["interval_ms"] > 50:
                        tails.append({
                            "tag": tag,
                            "frame": i + 1,
                            "interval_ms": row["interval_ms"],
                            "queue_wait_ms": row["queue_wait_ms"]
                        })
                    rows.append(row)
            if reference is not None and counts != reference:
                raise ValueError(f"Frame counts changed: {tag}")
            reference = counts
            rates.append(300000 / (run[-1]["end_ms"] - run[59]["end_ms"]))
        intervals = distribution(r["interval_ms"] for r in rows)
        results[group] = {
            "fps": 1000 / intervals["mean"],
            "round_fps": rates,
            "intervals_over_50ms": tails,
            "interval_ms": intervals,
            "pipeline_ms": distribution(r["pipeline_ms"] for r in rows)
        }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory",
        type=Path
    )
    directory = parser.parse_args().directory
    report = {}
    for name in ("late", "shared"):
        report[name] = trace(
            directory / f"{name}.sqlite",
            name == "shared"
        )
    report["benchmark"] = benchmark(directory)
    print(json.dumps(
        report,
        indent=2,
        allow_nan=False
    ))
