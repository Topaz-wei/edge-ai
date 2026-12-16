#!/bin/bash
# 从冻结的 H3 构建入口生成独立实验程序，复用同一套编译选项和静态库。
set -eu
cd "$(dirname "$0")/../../build-selective/tensorrt-rtmdet-hand"
source_dir=../../tensorrt-rtmdet-hand/apps
target=../../build-constraints
mkdir -p "$target"
patch -s -o - "$source_dir/build_selective_fp16.cpp" < "$source_dir/h4_constraints.patch" > "$target/build_constraint.cpp"
rules=CMakeFiles/rtmdet_selective_fp16.dir
read -ra includes <<< "$(sed -n 's/^CXX_INCLUDES = //p' "$rules/flags.make")"
read -ra flags <<< "$(sed -n 's/^CXX_FLAGS = //p' "$rules/flags.make")"
read -ra libs <<< "$(sed 's/^.* -o rtmdet_selective_fp16  *//' "$rules/link.txt")"
/usr/bin/c++ "${includes[@]}" "${flags[@]}" "$target/build_constraint.cpp" -o "$target/rtmdet_constraints" "${libs[@]}"
