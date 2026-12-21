"""H5.10.6 分开统计同帧分支墙钟、NVTX 主机区间和 GPU 内核时序。"""
import csv
import json
import sqlite3
import sys
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

from analyze_camera_architecture import distribution
from analyze_h55 import duration, overlap, ranges
from analyze_h553 import read_run
from analyze_h56 import load_run
from analyze_h510 import one
from benchmark_h5106 import MODES, ORDER, verify

WARMUP = 60
HOST = {
    "scene": "Scene Branches",
    "hand": "Hand Branch",
    "finish": "Detector Finish",
    "yolo": "YOLO Frame",
    "upload": "BGR Upload",
    "pre": "CUDA Preprocess",
    "submit": "TensorRT Inference",
    "post": "CUDA Postprocess",
    "download": "Results Download"
}
METRICS = (
    "pipeline_ms", "scene_rtmdet_ms", "scene_yolo_ms", "scene_hand_end_ms",
    "scene_yolo_end_ms", "scene_join_wait_ms", "scene_rtmpose_ms",
    "scene_roi_prepare_ms", "acquire_ms", "grab_ms", "retrieve_ms"
)


def wall(
    db,
    count,
    parallel
):
    labels = {}
    for key, label in HOST.items():
        labels[key] = ranges(
            db,
            label
        )
    if any(len(spans) != count for spans in labels.values()):
        raise ValueError("Incomplete host timeline")
    for i in range(count):
        frame = {key: spans[i] for key, spans in labels.items()}
        start, end, tid = frame["scene"]
        if any(not start <= a <= b <= end for a, b, _ in frame.values()):
            raise ValueError("NVTX outside frame")
        if (tid != frame["yolo"][2]) != bool(parallel):
            raise ValueError("Unexpected worker thread")
        durations = {key: b - a for key, (a, b, _) in frame.items()}
        durations["det_submit"] = frame["finish"][0] - frame["hand"][0]
        durations["yolo_before_submit"] = frame["submit"][0] - frame["yolo"][0]
        durations["yolo_start"] = frame["yolo"][0] - start
        yield frame, durations


def device(
    kernels,
    frame,
    graph,
    reference
):
    # 仅有一帧在推理。YOLO 独占其流，检测结束前的其余内核包含检测辅助流。
    stream = one({k[2] for k in kernels if k[3] == "sumPixels"})
    hand = one({k[2] for k in kernels if k[3] == "resizeBgr"})
    if stream == hand:
        raise ValueError("Expected distinct application streams")
    yolo = [k for k in kernels if k[2] == stream]
    infer = [k for k in yolo if k[4] is not None]
    det = [
        k for k in kernels if k[2] != stream and k[1] <= frame["finish"][1]
        and k[3] != "resizeBgr"
    ]
    pose = [k for k in kernels if k[2] == hand and k[0] >= frame["finish"][1]]
    if not infer or not det or any((k[4] is not None) != bool(graph) for k in det):
        raise ValueError("Unexpected Graph nodes")
    if any(k[2] not in (stream, hand) and k[1] > frame["finish"][1] for k in kernels):
        raise ValueError("Unclassified auxiliary stream")
    for label, group in (("yolo", infer), ("det", det)):
        signature = Counter(k[3] for k in group)
        if reference.setdefault(label, signature) != signature:
            raise ValueError(f"Kernel set changed for {label}")
    people = [k[:2] for k in yolo]
    model = [k[:2] for k in infer]
    detection = [k[:2] for k in det]
    downstream = [k[:2] for k in pose]
    start = frame["yolo"][0]
    finish = frame["yolo"][1]
    if not start <= people[0][0] <= people[-1][1] <= finish:
        raise ValueError("YOLO kernels outside branch")
    det_start = min(a for a, _ in detection)
    det_end = max(b for _, b in detection)
    return {
        "det_start": det_start - frame["hand"][0],
        "det_span": det_end - det_start,
        "det_busy": duration(detection),
        "det_gaps": det_end - det_start - duration(detection),
        "det_after": frame["finish"][1] - det_end,
        "det_aux_count": sum(k[2] != hand for k in det),
        "det_overlap": overlap(
            people,
            detection
        ),
        "pose_overlap": overlap(
            people,
            downstream
        ),
        "yolo_to_first": people[0][0] - start,
        "yolo_pre_span": model[0][0] - people[0][0],
        "yolo_model_span": model[-1][1] - model[0][0],
        "yolo_model_busy": duration(model),
        "yolo_post_span": people[-1][1] - model[-1][1],
        "yolo_after": finish - people[-1][1],
        "yolo_busy": duration(people),
        "yolo_graph_start": model[0][0] - start,
        "det_before_yolo_graph": det_end <= model[0][0]
    }


def timeline(
    prefix,
    rows,
    mode,
    trace,
    reference
):
    parallel, graph = MODES[mode]
    db = sqlite3.connect(
        prefix.with_suffix(".sqlite").resolve().as_uri() + "?mode=ro",
        uri=True
    )
    with closing(db):
        if trace:
            kernels = db.execute("""
                SELECT k.start,k.end,k.streamId,s.value,k.graphNodeId
                FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
                ORDER BY k.start
            """).fetchall()
            starts = [k[0] for k in kernels]
            calls = db.execute("""
                SELECT r.start,r.end,r.globalTid,s.value
                FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id=r.nameId
                ORDER BY r.start
            """).fetchall()
            api_starts = [c[0] for c in calls]
        frames = wall(
            db,
            len(rows) + WARMUP,
            parallel
        )
        for i, (frame, times) in enumerate(frames):
            if i < WARMUP:
                continue
            row = rows[i - WARMUP]
            if trace:
                start, end, _ = frame["scene"]
                left = bisect_left(
                    starts,
                    start
                )
                right = bisect_left(
                    starts,
                    end
                )
                gpu = device(
                    kernels[left:right],
                    frame,
                    graph,
                    reference
                )
                # 单独核对 YOLO 预处理范围内的主机 API，不能当作设备 memset 或内核时间。
                begin, stop, tid = frame["pre"]
                lo = bisect_left(
                    api_starts,
                    begin
                )
                hi = bisect_left(
                    api_starts,
                    stop
                )
                for api in ("cudaMemsetAsync", "cudaLaunchKernel"):
                    times["yolo_pre_" + api] = sum(
                        b - a for a, b, owner, name in calls[lo:hi]
                        if owner == tid and name.startswith(api) and b <= stop
                    )
                row["det_aux_count"] = gpu.pop("det_aux_count")
                row["det_before_yolo_graph"] = int(gpu.pop("det_before_yolo_graph"))
                if not parallel and (gpu["det_overlap"] or gpu["pose_overlap"]):
                    raise ValueError("Serial overlap")
                times.update(gpu)
            # SQLite 以纳秒记录。派生 CSV 沿用视频流水线的毫秒口径。
            for key, value in times.items():
                row[key + "_ms"] = value / 1e6


def tag_frequency(
    rows,
    samples
):
    # 相机时间戳与 Python monotonic 均为 CLOCK_MONOTONIC。取覆盖消费区间的前后采样点。
    stamps = [float(s["monotonic_s"]) * 1000 for s in samples]
    hz = [int(s["hz"]) for s in samples]
    for row in rows:
        row["sampled_mhz"] = None
        if row["completion_age_ms"] < 0:
            continue
        end = row["capture_timestamp_ms"] + row["completion_age_ms"]
        left = bisect_right(
            stamps,
            end - row["pipeline_ms"]
        ) - 1
        right = bisect_left(
            stamps,
            end
        )
        if left < 0 or right >= len(stamps):
            continue
        # 采样周期约 50 ms，剔除跨频率及采样间断的区间。
        if any(stamps[i + 1] - stamps[i] > 75 for i in range(left, right)):
            continue
        if hz[left] > 0 and len(set(hz[left:right + 1])) == 1:
            row["sampled_mhz"] = hz[left] / 1e6


def summary(rows):
    fields = list(METRICS)
    if "scene_ms" in rows[0]:
        fields.extend(key + "_ms" for key in HOST)
        fields.extend(["det_submit_ms", "yolo_before_submit_ms", "yolo_start_ms"])
    if "det_span_ms" in rows[0]:
        fields.extend(key for key in rows[0] if key.startswith(("yolo_", "det_", "pose_overlap")))
    report = {key: distribution(r[key] for r in rows) for key in set(fields)}
    report["yolo_last"] = sum(int(r["scene_yolo_last"]) for r in rows)
    report["by_hands"] = {}
    for count in sorted({int(r["scene_hand_count"]) for r in rows}):
        subset = [r for r in rows if r["scene_hand_count"] == count]
        report["by_hands"][count] = {
            key: distribution(r[key] for r in subset) for key in set(fields)
        }
    if "interval_ms" in rows[0]:
        report["interval_ms"] = distribution(r["interval_ms"] for r in rows)
        report["fps"] = 1000 / report["interval_ms"]["mean"]
        report["over50"] = sum(r["interval_ms"] > 50 for r in rows)
        report["over100"] = sum(r["interval_ms"] > 100 for r in rows)
        report["age_ms"] = distribution(r["completion_age_ms"] for r in rows if r["completion_age_ms"] >= 0)
        for count, group in report["by_hands"].items():
            group["age_ms"] = distribution(
                r["completion_age_ms"] for r in rows
                if r["scene_hand_count"] == count and r["completion_age_ms"] >= 0
            )
    if "sampled_mhz" in rows[0]:
        matched = defaultdict(list)
        for row in rows:
            if row["sampled_mhz"] is not None:
                matched[f'{row["sampled_mhz"]:g}MHz_{int(row["scene_hand_count"])}'].append(row)
        report["frequency_hands"] = {
            label: {key: distribution(r[key] for r in group) for key in METRICS}
            for label, group in matched.items()
        }
        report["frequency_matched"] = sum(map(len, matched.values()))
    return report


def analyze(root):
    meta = json.loads((root / "metadata.json").read_text())
    suite = meta["suite"]
    if meta["order"] != list(ORDER[suite]):
        raise ValueError("Schedule changed")
    baseline = None
    reference = {}
    report = {}
    groups = defaultdict(list)
    for index, slot in enumerate(ORDER[suite], 1):
        mode = list(MODES)[slot]
        name = "off" if suite == "camera" else "gpu"
        prefix = root / f"{name}-{index}-{mode}"
        hashes = verify(
            prefix,
            mode
        )
        if hashes != meta["engines"]:
            raise ValueError("Engines changed")
        if suite == "camera":
            rows, _ = read_run(
                root,
                prefix.name
            )
        else:
            if suite == "trace":
                with prefix.with_suffix(".csv").open() as file:
                    raw = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(file)]
                if [r["frame"] for r in raw] != list(range(1, 121)):
                    raise ValueError("Incomplete trace")
                rows = raw[WARMUP:]
            else:
                _, rows = load_run(prefix)
                for row in rows:
                    row["interval_ms"] = row["interval"]
            counts = [(r["scene_person_count"], r["scene_hand_count"], r["scene_pose_batches"]) for r in rows]
            if baseline is None:
                baseline = counts
            if baseline != counts:
                raise ValueError("Fixed counts differ")
        if suite in ("trace", "host"):
            timeline(
                prefix,
                rows,
                mode,
                suite == "trace",
                reference
            )
            with prefix.with_suffix(".timing.csv").open("w") as file:
                writer = csv.DictWriter(
                    file,
                    list(rows[0])
                )
                writer.writeheader()
                writer.writerows(rows)
        with prefix.with_suffix(".freq.csv").open() as file:
            freq = list(csv.DictReader(file))
        if suite == "camera":
            tag_frequency(
                rows,
                freq
            )
        groups[mode].extend(rows)
        report[prefix.name] = summary(rows)
        report[prefix.name]["process_mhz"] = distribution(int(r["hz"]) / 1e6 for r in freq)
    for mode, rows in groups.items():
        report[mode] = summary(rows)
    if reference:
        report["kernels_per_inference"] = {
            k: sum(v.values()) for k, v in reference.items()
        }
    text = json.dumps(
        report,
        indent=2,
        sort_keys=True
    )
    (root / "summary.json").write_text(text)


if __name__ == "__main__":
    analyze(Path(sys.argv[1]))
