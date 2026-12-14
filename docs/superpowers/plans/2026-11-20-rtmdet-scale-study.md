# H3.2-B 离线 Scale Study

依据：用户本轮详细实验要求。只读取既有 ORT activation、ONNX 权重和 cache；不构建 Engine，不使用 validation。

1. 测试并实现 FP64 全元素 QDQ 指标：signed INT8 [-128,127]、ties-to-even、逐通道统计、零范数语义。
2. 校验已有 capture 哈希；对 706/702/714/710/752 使用 calibration 的 current、六种绝对值 percentile、absmax、32 点几何网格。全部候选精确计算，不用直方图近似。
3. 以 calibration MSE 选 per-tensor 候选；逐通道独立使用相同候选类型并包含全局最佳 R，形成候选集 oracle。冻结后评价 development；保存全部候选、范围、逐通道结果及身份。
4. 对 Conv_0/3/6/9/12 权重按输出通道 absmax/127 做孤立 QDQ。
5. 输出误差/range 曲线、通道对照、HTML、报告；验证现有资产未变并作独立审阅。

边界：有限候选最优不是数学全局最优；oracle 不是可部署 TensorRT activation 模式；单张量 QDQ 不是端到端精度。
