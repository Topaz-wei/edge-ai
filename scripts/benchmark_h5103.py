"""H5.10.3 对照手部检测和姿态结果的普通与锁页回传，保留相同的流同步。"""
import argparse
import csv
import json
from pathlib import Path

from analyze_h510 import analyze
from benchmark_h59 import collect
from benchmark_h510 import batch_changes
from benchmark_h5102 import configuration, run_video, startup, summarize

MODES = {"page": (0, 0), "det": (1, 0), "pose": (0, 1), "both": (1, 1)}
ORDER = {
    "fixed": (*MODES, *reversed(MODES)),
    "trace": tuple(MODES),
    "camera": ("page", "both", "both", "page")
}


def settings(
    prefix,
    mode,
    suite
):
    detector, pose = MODES[mode]
    text = configuration(
        prefix,
        "dynamic",
        suite
    )
    lines = [
        line for line in text.splitlines()
        if not line.strip().startswith(("detector_pinned:", "pose_pinned:"))
    ]
    return "\n".join(lines).replace(
        "    detector_cuda: 1",
        f"    detector_cuda: 1\n    detector_pinned: {detector}\n    pose_pinned: {pose}"
    ) + "\n"


def process(
    root,
    suite,
    replay
):
    live = suite == "camera"
    groups = {mode: [] for mode in ORDER[suite]}
    signature = None
    report = {}
    for index, mode in enumerate(ORDER[suite]):
        name = ("off" if live else "gpu") + f"-{index + 1}-{mode}"
        prefix = root / name
        print(
            name,
            flush=True
        )
        if not replay:
            run_video(
                prefix,
                settings(
                    prefix,
                    mode,
                    suite
                ),
                suite
            )
        startup(
            prefix,
            "dynamic"
        )
        detector, pose = MODES[mode]
        marker = f"Pinned results detector={detector} pose={pose}"
        if marker not in prefix.with_suffix(".log").read_text().splitlines():
            raise ValueError(f"Missing {marker}")
        if suite == "trace":
            continue
        actual, rows = collect(
            prefix,
            1,
            live,
            True
        )
        if signature is None:
            signature = actual
        if actual != signature:
            raise ValueError("Engine or fixed frame counts changed")
        with prefix.with_suffix(".csv").open() as stream:
            counts = [int(float(r["scene_hand_count"])) for r in csv.DictReader(stream)]
        changes = list(batch_changes(counts))
        for row in rows:
            row["changed"] = changes[int(row["frame"]) - 1]
        groups[mode].extend(rows)
        report[name] = summarize(rows)
    if suite == "trace":
        analyze(
            root,
            MODES,
            detector_mode="h58",
            pinned_modes=MODES
        )
        return
    for mode, rows in groups.items():
        report[mode] = summarize(rows)
    text = json.dumps(
        report,
        indent=2
    )
    (root / "summary.json").write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "suite",
        choices=ORDER
    )
    parser.add_argument(
        "directory",
        type=Path
    )
    parser.add_argument(
        "--analyze",
        action="store_true"
    )
    args = parser.parse_args()
    args.directory.mkdir(
        parents=True,
        exist_ok=True
    )
    process(
        args.directory.resolve(),
        args.suite,
        args.analyze
    )
