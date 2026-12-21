"""汇总 H5.10.6.1 对照，检查频率命中、采样连续性、引擎和回放检测计数。"""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys

from analyze_camera_architecture import distribution
from analyze_h553 import read_run
from analyze_h56 import load_run
from analyze_h5106 import summary
from benchmark_h5106 import verify
from benchmark_h51061 import schedule


def adjusted(
    left,
    right
):
    # 两组使用相同的手数权重。只对均值做标准化，分位数仍保留实测值。
    weights = {
        n: min(left[n]["age_ms"]["n"], right[n]["age_ms"]["n"])
        for n in left.keys() & right.keys()
    }
    total = sum(weights.values())
    if not total:
        return None
    return {
        "weights": weights,
        "age_ms": [
            sum(group[n]["age_ms"]["mean"] * w for n, w in weights.items() if w) / total
            for group in (left, right)
        ]
    }


def window(
    samples,
    rows,
    end,
    hz
):
    # 回放用 CSV 落盘时刻近似结束点。两端留出余量，降低写文件及功率刷新造成的偏差。
    start = end - sum(row["interval_ms"] for row in rows) / 1000
    valid = [s for s in samples if start + 0.25 <= s["time"] <= end - 0.25]
    points = [start + 0.25] + [s["time"] for s in valid] + [end - 0.25]
    if not valid or max(b - a for a, b in zip(points, points[1:])) > 0.25:
        raise ValueError("Incomplete telemetry")
    if hz and any(s["hz"] != hz for s in valid):
        raise ValueError(f"Off-target samples at {hz} Hz")
    return valid


def analyze(root):
    if (root / "original.txt").read_text() != (root / "after.txt").read_text():
        raise ValueError("Frequency limits were not restored")
    locked = not (root / "gpu-1-0-parallel.json").exists()
    inputs = set()
    reference = None
    groups = defaultdict(list)
    telemetry = defaultdict(list)
    rounds = defaultdict(list)
    for i, (hz, mode) in enumerate(schedule(locked), 1):
        for label in ("gpu", "off"):
            prefix = root / f"{label}-{i}-{hz}-{mode}"
            meta = json.loads(prefix.with_suffix(".json").read_text())
            engines = verify(
                prefix,
                mode
            )
            inputs.add((meta["binary"], *engines))
            if len(inputs) != 1 or engines != meta["engines"]:
                raise ValueError("Binary or engines changed")
            if hz and meta["limits"] != [hz, hz]:
                raise ValueError("Unexpected frequency limits")
            if label == "off":
                rows, _ = read_run(
                    root,
                    prefix.name
                )
                end = (rows[-1]["capture_timestamp_ms"] + rows[-1]["completion_age_ms"]) / 1000
            else:
                (_, counts), rows = load_run(prefix)
                if reference is None:
                    reference = counts
                if reference != counts:
                    raise ValueError("Inconsistent detection counts")
                for row in rows:
                    row["interval_ms"] = row["interval"]
                end = meta["csv_end"]
            with prefix.with_suffix(".samples.csv").open() as file:
                samples = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(file)]
            key = f"{label}-{hz}-{mode}"
            telemetry[key].extend(window(
                samples,
                rows,
                end,
                hz
            ))
            groups[key].extend(rows)
            rounds[key].append(summary(rows))
    results = {}
    for key, rows in groups.items():
        report = summary(rows)
        report["runs"] = rounds[key]
        samples = telemetry[key]
        report["hz"] = Counter(int(s["hz"]) for s in samples)
        for field in ("gpu_pct", "cpu_pct", "temp_c", "gpu_soc_w", "total_w"):
            report[field] = distribution(s[field] for s in samples)
        report["gpu_soc_mj"] = 1000 * report["gpu_soc_w"]["mean"] / report["fps"]
        results[key] = report
    for hz in {hz for hz, _ in schedule(locked)}:
        base = results[f"off-{hz}-parallel"]
        graph = results[f"off-{hz}-parallelgraph"]
        graph["adjusted_comparison"] = adjusted(
            base["by_hands"],
            graph["by_hands"]
        )
    return results


if __name__ == "__main__":
    print(json.dumps(
        analyze(Path(sys.argv[1])),
        indent=2
    ))
