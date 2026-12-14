# H3.1-C 单点Pilot执行计划

> 使用superpowers:executing-plans在当前会话实施；用户已明确选择1521/702/752、四精度和观测扰动验证。

**Goal:** 三个独立单点，各构建FP32/FP16/INT8，8图Pilot后再判断扩展价值。

**Architecture:** 复用冻结rtmdet_probe C++入口，不修改Builder、calibrator和正式模型；新增Python单点准备/采集与报告脚本。

**Spec:** 用户本轮强制验证条件及[真实计算图](../../tensorrt-rtmdet-hand/docs/h3-stem-stage1-graph.md)。

- [x] 单点派生函数测试：仅保留1442/1415并增加一个观测点；未知节点/重复输出拒绝。
- [x] 准备validation/h3-single-probes/{1521,702,752}，保存每点独立ONNX、审计、8图配置及哈希锁；285校准固定顺序。
- [x] 每点ORT与三种TRT精度采集；统一2GiB、TF32 OFF、INT8+FP16 fallback；独立新cache，原始资产不变。
- [x] 每点每精度中间指标与同精度原engine末端1442/1415 MAE/RMSE/MaxAbs、检测数量、missing/extra全部报告；同时记录相对ORT检测，不能混淆两种基线。
- [x] Inspector检查首层融合变化；记录实际可见精度，不用cache条目猜精度。
- [x] Pilot评估是否扩展：报告连续扰动指标及逐点判断；高侵入性点不自动扩展。不相减不同engine的Relative L2来推导局部算子误差。
- [x] 四精度完成/哈希/测试/页面检查，保存报告与阶段状态；不提交Git。
