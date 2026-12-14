# RTMDet H3.1-B Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 四精度比较13个中间Activation，并量化暴露输出对最终检测的扰动。

**Architecture:** Python负责图核验、派生资产、ORT及统计；独立C++入口复用公共Builder/Runner和现有RTMDet校准器。正式源文件与实验结果不覆盖。

**Tech Stack:** ONNX、ONNX Runtime、TensorRT 8.5.2、CUDA 11.4、C++17、NumPy。

**Spec:** [设计与真实节点表](../specs/2026-11-17-rtmdet-activation-diagnosis.md)

## Global Constraints

- Workspace=2 GiB、TF32 OFF、输入[1,3,320,320]、FP32 I/O。
- INT8使用EntropyCalibrator2、FP16 fallback ON、285个冻结校准输入和独立cache。
- 开发集先8图再46图；validation258图不使用；正式0.3阈值不变。
- 不自动提交Git，不改动已有H3输入锁所保护的源码或产物。

## Review Focus

- 节点名存在但含义/shape变化：派生前核验生产者、消费者与形状。
- 零范数/NaN：指标明确不可计算，不产生虚假的高相似度。
- 输出数量多于旧模型：按名字和shape读取，禁止靠顺序猜含义。
- 校准或推理中断：拒绝完成标记和不完整数据分析。
- 暴露输出改变融合：最终输出与同精度原engine逐项对照，保留扰动结果。

### Task 1：图准备与指标

Files: 新建 `tensorrt-rtmdet-hand/scripts/prepare_activation_probe.py`、`activation_metrics.py`、`tests/test_activation_probe.py`。

- [x] 先写并运行失败测试：同值误差0/cosine1、两倍缩放cosine1/relativeL2=1、零范数未定义、NaN、shape错误。
- [x] 实现指标函数，增加mean/std；测试通过。
- [x] 核验13个真实节点并暴露输出，保留原始最终输出；生成节点映射、15输出配置和输入锁。
- [x] 在8张代表图执行ORT，验证派生最终输出与原始ORT；节点缺失/shape不符应拒绝。

### Task 2：C++诊断执行入口

Files: 新建 `tensorrt-rtmdet-hand/apps/activation_probe.cpp`，仅追加模块CMake目标 `rtmdet_probe`。

- [x] 实现build-fp32/build-fp16/build-int8/run；复用edge_trt_builder、edge_trt_runtime和DetectorCalibrator。
- [x] run按名字核验15个FP32输出shape，输入检查长度/有限性，保存raw与Inspector；构建/运行拒绝覆盖。
- [x] INT8输出独立cache/meta，验证消耗285条；校准/构建失败不得标记完成。
- [x] 编译新目标并运行既有RTMDet测试；确认原有冻结可执行文件哈希不变。

### Task 3：采集、分析与报告

Files: 新建 `scripts/capture_activation_probe.py`、`scripts/analyze_activation_probe.py`（均位于RTMDet模块）。

- [x] 三种TRT精度顺序构建，日志独立，完成后记录哈希和Inspector。
- [x] 8图四精度采集完成并验证输出身份，再扩展46图；中断可从已验证完成的阶段续跑。
- [x] 逐图、逐节点计算指标及同精度原engine最终输出扰动；生成分尺度曲线和HTML。
- [x] 记录最早可观测偏离区间与证据限制；若观测改变原有失败现象，报告需要缩小观测集合，不能宣称定位根因。
- [x] 保存 `benchmarks/h3-activation.json`、`docs/h3-activation.md`；README链接并同步阶段状态。
- [x] 验证输入锁、raw长度/有限性、页面链接、测试及git diff --check。
