"""H5.10 以同帧 CUDA 时间线分离主机调用、设备执行、模型间隔与内核重叠。"""
import csv
import json
import sqlite3
import sys
from bisect import bisect_left
from collections import defaultdict
from contextlib import closing
from pathlib import Path

from analyze_camera_architecture import distribution
from analyze_h55 import duration, overlap, ranges
from benchmark_h510 import MODES, batch_changes

# SQLite 时间戳为纳秒，除帧号和手数外输出统一为微秒。
WARMUP = 60


def one(values):
    (value,) = values
    return value


def timed(
    spans,
    start,
    end
):
    return sum(b - a for a, b in spans if start <= a <= b <= end)


def inspect(
    db,
    rows,
    mode,
    pinned=(False, False)
):
    frames = ranges(
        db,
        "Scene Branches"
    )
    finishes = ranges(
        db,
        "Detector Finish"
    )
    if len(rows) != 120 or len(frames) != len(rows) or len(finishes) != len(rows):
        raise ValueError("Incomplete NVTX or CSV")
    origin = frames[0][0]
    kernels = db.execute(
        """SELECT k.start,k.end,k.streamId,s.value,k.correlationId
        FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id
        WHERE k.start>=? ORDER BY k.start""",
        (origin,)
    ).fetchall()
    starts = [k[0] for k in kernels]
    streams = {k[2] for k in kernels if k[3] == "resizeBgr"}
    hand = one(streams)
    yolo = one({k[2] for k in kernels if k[3] == "sumPixels"})
    if hand == yolo:
        raise ValueError("Expected independent streams")
    copies = db.execute(
        """SELECT start,end,bytes,copyKind,correlationId FROM CUPTI_ACTIVITY_KIND_MEMCPY
        WHERE streamId=? AND start>=? ORDER BY start""",
        (hand, origin)
    ).fetchall()
    memsets = db.execute(
        "SELECT start,end FROM CUPTI_ACTIVITY_KIND_MEMSET WHERE streamId=? AND start>=?",
        (hand, origin)
    ).fetchall()
    # 混合模式下按每笔传输的关联编号检查目标内存类型。
    memory_types = dict(db.execute(
        """SELECT c.correlationId,typ.label FROM CUPTI_ACTIVITY_KIND_MEMCPY c
        JOIN ENUM_CUDA_MEM_KIND typ ON typ.id=c.dstKind
        WHERE c.streamId=? AND c.copyKind=2 AND c.start>=?""",
        (hand, origin)
    ))
    api = db.execute(
        """SELECT r.start,r.end,s.value,r.correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME r
        JOIN StringIds s ON s.id=r.nameId WHERE r.globalTid=? AND r.start>=?
        AND (s.value LIKE 'cudaStreamSynchronize%' OR s.value LIKE 'cudaMemcpyAsync%'
        OR s.value LIKE 'cudaLaunchKernel%')""",
        (frames[0][2], origin)
    ).fetchall()
    host = {cid: (a, b) for a, b, _, cid in api}
    syncs = [(a, b) for a, b, name, _ in api if name.startswith("cudaStreamSynchronize")]
    marks = defaultdict(list)
    for name, stamp in db.execute(
        "SELECT text,start FROM NVTX_EVENTS WHERE globalTid=? AND text LIKE 'CPU %' ORDER BY start",
        (frames[0][2],)
    ):
        marks[name].append(stamp)

    changes = list(batch_changes(int(float(row["scene_hand_count"])) for row in rows))
    output = []
    for index, row in enumerate(rows):
        start, end, tid = frames[index]
        first, last, owner = finishes[index]
        hands = int(float(row["scene_hand_count"]))
        if owner != tid or not start <= first < last <= end or hands > 4:
            raise ValueError("Unexpected frame order or batch")
        window = kernels[bisect_left(starts, start):bisect_left(starts, end)]
        main = [k for k in window if k[2] == hand]
        people = [(a, b) for a, b, sid, _, _ in window if sid == yolo]
        if not people or main[0][3] != "resizeBgr" or any(k[1] > end for k in window):
            raise ValueError("Incomplete kernels")
        result = {"frame": index + 1, "hands": hands}
        # 用自定义 kernel 的边界定位 TensorRT 主流内核，不把引擎辅助流归到任一分支。
        names = [k[3] for k in main]
        for name, expected in {
            "selectHands": mode != "h58",
            "buildTransforms": mode == "h59" and hands > 0,
            "sample": hands > 0,
            "findPeaks": hands > 0
        }.items():
            if names.count(name) != int(expected):
                raise ValueError(f"{mode} frame {index + 1} unexpected {name}")
        det_end = next((i for i, name in enumerate(names) if name in ("selectHands", "sample")), len(main))
        det = [(k[0], k[1]) for k in main[1:det_end]]
        hand_spans = [(k[0], k[1]) for k in main]
        result["hand_busy"] = duration(hand_spans)
        result["yolo_busy"] = duration(people)
        result["overlap"] = overlap(
            hand_spans,
            people
        )
        result["det_overlap"] = overlap(
            det,
            people
        )
        if hands:
            sample = names.index("sample")
            pose = [(k[0], k[1]) for k in main[sample + 1:names.index("findPeaks")]]
            result["pose_overlap"] = overlap(
                pose,
                people
            )
            result["det_to_sample"] = main[sample][0] - det[-1][1]
            # 扣除手部主流上可见的拷贝、清零、NMS 和矩阵等活动；其他流仍可能工作。
            gap = [(det[-1][1], pose[0][0])]
            work = hand_spans + [(a, b) for a, b, *_ in copies if start <= a < end]
            work.extend((a, b) for a, b in memsets if start <= a < end)
            result["hand_idle"] = duration(gap) - overlap(
                gap,
                work
            )
            result["yolo_in_gap"] = overlap(
                gap,
                people
            )
            result["det_to_pose"] = pose[0][0] - det[-1][1]
            state = "switch" if changes[index] else "same"
            result[f"gap_{hands}_{state}"] = result["det_to_pose"]
        for tag, name, cpu in (
            ("nms", "selectHands", mode == "h58"),
            ("affine", "buildTransforms", mode != "h59")
        ):
            if tag == "affine" and not hands:
                continue
            if cpu:
                label = "CPU NMS" if tag == "nms" else "CPU affine"
                begin = one([t for t in marks[label + " begin"] if start <= t < end])
                finish = one([t for t in marks[label + " end"] if begin <= t < end])
                result[tag + "_cpu"] = finish - begin
            else:
                a, b, _, _, cid = main[names.index(name)]
                launch, returned = host[cid]
                result[tag + "_gpu"] = b - a
                result[tag + "_launch"] = returned - launch
                result[tag + "_submit_to_start"] = a - launch
        for stage, lo, hi, sizes in (
            ("det", first, last, [33600, 8400] if mode == "h58" else [2016]),
            ("pose", last, end, [336 * hands] if hands else [])
        ):
            # 按主机 API 的 correlationId 关联 D2H，避免把异步调用时间当成设备拷贝时间。
            transfers = [
                (a, b, size, cid) for a, b, size, kind, cid in copies
                if kind == 2 and size in sizes and lo <= a <= b <= hi
            ]
            if [t[2] for t in transfers] != sizes:
                raise ValueError(f"Unexpected {stage} D2H at {index + 1}")
            if not sizes:
                continue
            expected = "Pinned" if pinned[0 if stage == "det" else 1] else "Pageable"
            for transfer in transfers:
                actual = memory_types[transfer[3]]
                if actual != expected:
                    raise ValueError(f"{stage} frame {index + 1}: expected {expected}, got {actual}")
            calls = [host[t[3]] for t in transfers]
            result[stage + "_copy_api"] = timed(
                calls,
                lo,
                hi
            )
            if result[stage + "_copy_api"] != duration(calls):
                raise ValueError("Result copy API outside host range")
            result[stage + "_copy_before_device"] = sum(
                max(0, min(host[cid][1], a) - host[cid][0]) for a, _, _, cid in transfers
            )
            result[stage + "_copy_kernel_overlap"] = overlap(
                calls,
                hand_spans
            )
            result[stage + "_copy_gpu"] = sum(t[1] - t[0] for t in transfers)
            sync_begin, sync_end = one([(a, b) for a, b in syncs if calls[-1][1] <= a <= b <= hi])
            result[stage + "_sync"] = sync_end - sync_begin
            result[stage + "_copy_and_sync"] = result[stage + "_copy_api"] + result[stage + "_sync"]
            # 去掉回传 API 内等待模型完成的部分，观察结果就绪至主机可读的间隔。
            if stage == "pose":
                produced = main[names.index("findPeaks")][1]
            elif mode == "h58":
                produced = det[-1][1]
            else:
                produced = main[names.index("selectHands")][1]
            if produced > transfers[0][0] or transfers[-1][1] > sync_end:
                raise ValueError(f"Unexpected {stage} output order at frame {index + 1}")
            result[stage + "_kernel_to_sync_end"] = sync_end - produced
            if stage == "pose":
                # 批次切换与 TensorRT 可能引入额外同步以及 192、256 字节的元数据传输。
                prior = [(a, b) for a, b in syncs if lo <= a <= b <= calls[0][0]]
                result["pose_prior_sync"] = sum(b - a for a, b in prior)
                result["pose_metadata_api"] = sum(
                    host[cid][1] - host[cid][0] for a, b, size, kind, cid in copies
                    if lo <= a <= b <= hi and size in (192, 256) and cid in host
                )
        if index >= WARMUP:
            output.append({k: v if k in ("frame", "hands") else v / 1000 for k, v in result.items()})
    return output


def analyze(
    root,
    modes=MODES,
    detector_mode=None,
    pinned_modes=None
):
    report = {}
    baseline = None
    for index, mode in enumerate(modes):
        prefix = root / f"gpu-{index + 1}-{mode}"
        with prefix.with_suffix(".csv").open() as stream:
            rows = list(csv.DictReader(stream))
        counts = [(r["frame"], r["scene_hand_count"], r["scene_person_count"], r["scene_pose_batches"]) for r in rows]
        if baseline is None:
            baseline = counts
        if counts != baseline:
            raise ValueError("Trace counts differ")
        db = sqlite3.connect(
            prefix.resolve().with_suffix(".sqlite").as_uri() + "?mode=ro",
            uri=True
        )
        with closing(db):
            samples = inspect(
                db,
                rows,
                detector_mode or mode,
                pinned_modes[mode] if pinned_modes else (False, False)
            )
        fields = sorted({key for row in samples for key in row})
        with prefix.with_suffix(".timing.csv").open("w") as stream:
            writer = csv.DictWriter(
                stream,
                fields
            )
            writer.writeheader()
            writer.writerows(samples)
        report[mode] = {
            key: distribution(row[key] for row in samples if key in row)
            for key in fields if key not in ("hands", "frame")
        }
    summary = json.dumps(
        report,
        indent=2
    )
    (root / "timing.json").write_text(summary)


if __name__ == "__main__":
    analyze(Path(sys.argv[1]))
