# RTMDet MinMax 对照实验

用户已指定切换 MinMax 并分析 INT8 结果。沿用 H3 的 ONNX、285 calibration 顺序、batch=1、46 development、2 GiB、TF32 OFF、FP16 fallback ON 及原验收阈值。

- 独立 MinMax C++ 入口与算法适配器，复用原数据供给器；公共 Builder 不变。
- 独立 engine/cache/配置/日志/Inspector；强制重新消费285张，不复用Entropy cache。
- 复用 H3 两条输入路径验证方法、ORT/FP32/FP16 对照和可视化。
- 比较 Entropy/MinMax 的前端范围、原始输出、检测框匹配与置信度；结论只适用于本次构建。
- 最终 validation 和正式性能benchmark不在本轮范围，原失败记录保留。
