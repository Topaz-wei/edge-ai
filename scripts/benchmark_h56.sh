#!/usr/bin/env bash
# 使用 H5.4 固定视频交替运行两种姿态处理路径，保留每轮配置、日志和逐帧计时。
set -euo pipefail
cd "$(dirname "$0")/.."
out="${1:-outputs/h56}"
mkdir -p "$out"
out=$(realpath "$out")
video="$PWD/outputs/h54-20261217/cycle.avi"
test -s "$video"
binary=build-shared/tensorrt-yolo/edge_video
for run in cpu1 gpu1 gpu2 cpu2 cpu3 gpu3; do
    prefix="$out/$run"
    if [[ -e "$prefix.yaml" || -e "$prefix.csv" || -e "$prefix.log" ]]; then
        echo "已有结果 $prefix，请指定新目录" >&2
        exit 1
    fi
    cuda=0
    if [[ "$run" == gpu* ]]; then
        cuda=1
    fi
    sed -e "s@^source:.*@source: \"$video\"@" \
        -e '/^capture_/d' -e 's/max_frames: 900/max_frames: 360/' \
        -e 's/^progress_log:.*/progress_log: 0/' \
        -e "s@^timing_csv:.*@timing_csv: \"$prefix.csv\"@" \
        -e "s@\"\\.\\./@\"$PWD/@g" -e 's/input_stage: camera/input_stage: business/' \
        -e "s/^    parallel:.*/    parallel: 1/" \
        -e 's/^    detector_cuda:.*/    detector_cuda: 0/' \
        -e "s/^    pose_cuda:.*/    pose_cuda: $cuda/" \
        configs/person-hands-benchmark.yaml > "$prefix.yaml"
    echo "$run"
    "$binary" "$prefix.yaml" > "$prefix.log" 2>&1
done
