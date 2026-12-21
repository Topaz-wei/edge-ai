#!/usr/bin/env bash
# H5.5.3 在相同双流配置下交叉开关进度日志，最后连续运行一分钟。
set -euo pipefail
cd "$(dirname "$0")/.."
directory=${1:?需要新的输出目录}
mkdir -p "$directory"
directory=$(realpath "$directory")
executable=build-shared/tensorrt-yolo/edge_video
for name in "${@:2}"; do
    case "$name" in
        on1|on2) enabled=1; frames=960 ;;
        off1|off2) enabled=0; frames=960 ;;
        continuous) enabled=1; frames=1860 ;;
        *) echo "未知组 $name" >&2; exit 1 ;;
    esac
    base="$directory/$name"
    set -C
    sed -e "s@\"../@\"$PWD/@g" \
        -e "s@^timing_csv:.*@timing_csv: \"$base.csv\"@" \
        -e "s/^max_frames:.*/max_frames: $frames/" \
        -e "s/^    parallel:.*/    parallel: 1/" \
        -e 's/^    detector_cuda:.*/    detector_cuda: 0/' \
        -e "s/^    pose_cuda:.*/    pose_cuda: 0/" \
        -e "s/^progress_log:.*/progress_log: $enabled/" \
        configs/person-hands-benchmark.yaml > "$base.yaml"
    echo "$name $(date -Is)"
    "$executable" "$base.yaml" > "$base.log" 2>&1
    grep -Fx "Frames: $frames" "$base.log"
done
