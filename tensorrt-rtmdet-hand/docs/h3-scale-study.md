<!-- H3.2-B：已有 FP32 activation 的离线量化范围研究，不构建或改写 TensorRT Engine。 -->
# H3.2-B：Scale Sweep、Per-channel Oracle 与 Weight QDQ

## 实测结论

当前证据更支持优先验证更合适的 per-tensor range，而不是立即判定早期 activation 必须采用 per-channel 表示或 FP16 fallback。五个 Tensor 的孤立 QDQ 误差都能被较好的单一 range 大幅降低；这并不等价于真实 Engine 检测恢复。

| Tensor | 最佳候选 R | Cal 当前 Entropy RelL2 | Cal 最佳 per-tensor | Cal oracle | Dev 最佳 per-tensor | Dev oracle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 706 | 12.23098 | 0.533488 | 0.007110 | 0.004953 | 0.009655 | 0.008248 |
| 702 | 6.12199 | 0.331113 | 0.008239 | 0.006138 | 0.017982 | 0.037211 |
| 714 | 33.48334 | 0.284615 | 0.012085 | 0.008541 | 0.023045 | 0.013408 |
| 710 | 14.93688 | 0.236948 | 0.017579 | 0.008081 | 0.016818 | 0.008516 |
| 752 | 19.36192 | 0.149404 | 0.025131 | 0.008468 | 0.029643 | 0.009759 |

所有最佳 per-tensor 候选均来自 32 点网格，不是 AbsMax。完整候选和逐通道指标保留在 JSON 与页面中；没有依据 development 改选。特别是 702 的 AbsMax 在 development 上比 calibration 所选最佳范围更好（RelL2 0.01182 vs 0.01798），该事实仅作泛化观察。

752 的 oracle 在 calibration 上由 0.02513 改善至 0.00847，说明逐通道范围仍有价值；但 per-tensor 已比当前 Entropy 的 0.1494 明显更好，不能据此宣判 per-tensor 无法使用。

### 权重对照

| 卷积 | Weight RelL2 | Cosine | SQNR (dB) |
| --- | ---: | ---: | ---: |
| Conv_0 | 0.005600 | 0.99998456 | 45.036 |
| Conv_3 | 0.009386 | 0.99995595 | 40.550 |
| Conv_6 | 0.008236 | 0.99996611 | 41.685 |
| Conv_9 | 0.003396 | 0.99999424 | 49.381 |
| Conv_12 | 0.006291 | 0.99998027 | 44.025 |

孤立 weight QDQ 误差远小于当前 Entropy activation QDQ 的量级，因此 activation range 是优先实验变量。不过权重误差与 activation 误差的归一化基准不同，且均不包含误差传播，不能据此排除实际权重量化贡献。

下一步建议先做不增加诊断输出的受控 range 干预，在正式开发集检查 Score/Bbox 是否恢复，并用 Inspector 检查范围边界与融合变化。是否采用 MinMax、手工范围或 FP16，应由该端到端实验决定；本轮没有执行这些构建。

## 研究对象与模型结构

模型数据流为：

```text
BGR 归一化输入 [1,3,320,320]
  → Stem：Conv + SiLU × 3
      702 [8,160,160] → 706 [8,160,160] → 710 [16,160,160]
  → Stage1：下采样 714 [16,80,80] → CSP/残差/注意力 → 752 [32,80,80]
  → Stage2 / Stage3 / Stage4
  → 双向多尺度 Neck
  → 三个并行尺度的分类 / 回归 Head
  → Score 1415 [1,2100,1] 与 Bbox 1442 [1,2100,4]
```

准确节点与结构见 [Stem/Stage1 计算图](h3-stem-stage1-graph.md)，上一轮完整分布见 [H3.2 范围分析](h3-range-analysis.md)。本轮五个 Tensor 都是原 H3 Inspector 可见的 INT8 边界；没有把 cache 中所有条目都当成实际 INT8 执行位置。

## 实验方法

只读上一轮保存的完整 ORT FP32 activation：285 张 calibration 与 46 张 development。不重新运行 ORT、不修改 ONNX、不构建 Engine、不重做校准、不使用 258 张 validation。

每个 Tensor 的 per-tensor 候选由 calibration 决定：

- 当前 Entropy cache 的 `R = 127 × scale`。
- `abs(activation)` 的 P99、P99.5、P99.9、P99.95、P99.99、P99.999。
- 全部 calibration 元素的 AbsMax。
- 从 `0.5 × min(Entropy R, P99)` 到 AbsMax 的 32 个对数等距 R。

每个候选都直接扫描完整 activation，以 FP64 计算 QDQ 和误差，不使用抽样或直方图中心近似。按 calibration SSE 最小选择最佳候选；在同一个 Tensor 内，最小 SSE、MSE、RMSE、Relative L2 是等价目标。该结果只是**所搜索有限候选集合中的最佳值**，不是连续域全局最优。

计算规则：

```text
scale = R / 127
q = round_to_even(clip(x / scale, -128, 127))
y = q × scale
error = y - x
```

图上的超界比例是参考值在 `[-128×scale, 127×scale]` 外的元素比例，不是原 TensorRT Engine 内部实测饱和率。

指标包含 MAE、RMSE、Max Abs、Relative L2、Cosine、SQNR、超界比例，以及每个通道的同组指标。SQNR 使用 `10 log10(sum(x²)/sum(error²))`；零信号或精确无误差使用显式状态和 null，不把 Infinity 写成非标准 JSON。

## Per-channel candidate oracle

每个通道独立使用该通道的六个绝对值分位数、AbsMax 和 `0.1…1 × channel AbsMax` 的 32 点对数网格。同时把选出的最佳 per-tensor R 放进每个通道候选集合。按 calibration 通道 SSE 逐通道选择，再固定到 development。

因此 oracle 的 calibration SSE 不会高于已选 per-tensor 候选；development 不保证此关系。Oracle 只用于评估表示能力差距，**不是 TensorRT 隐式 PTQ 可以直接部署的 activation 配置**。

所有选择都完成后才评价 development。页面绘出 development 对同一批固定 per-tensor R 的误差曲线用于观察，但代码不会从 development 重新选 R。

## Weight QDQ

从冻结的 pre-NMS ONNX 读取 Conv_0、Conv_3、Conv_6、Conv_9、Conv_12 的权重。按照输出通道计算 AbsMax/127，执行相同 QDQ；depthwise Conv_9 也以输出通道为单位。偏置不纳入此权重量化实验。

这是 ONNX initializer 的离线模拟，不是从 TensorRT Engine 导出的实际量化权重。Weight 与 activation 的孤立误差可用于比较量级，但不能直接比较对最终检测结果的贡献。

## 产物与复现

- [交互查看入口](../validation/h3-scale-study/review/index.html)：range 曲线、calibration/development 对照、逐通道曲线和权重表。
- `validation/h3-scale-study/results.json`：所有 per-tensor 候选、oracle 候选和完整逐通道指标。
- `validation/h3-scale-study/input-lock.json`：脚本、输入 activation 与前轮报告身份；原有来源 lock 在开始与结束核验。
- `benchmarks/h3-scale-study.json`：可入库的对照摘要。
- [指标实现](../scripts/scale_study_metrics.py)、[分析入口](../scripts/analyze_scale_study.py)、[可视化入口](../scripts/render_scale_study.py)。

```bash
OPENBLAS_NUM_THREADS=1 /home/ssd/anaconda3/envs/py38/bin/python tensorrt-rtmdet-hand/scripts/analyze_scale_study.py
/home/ssd/anaconda3/envs/py38/bin/python tensorrt-rtmdet-hand/scripts/render_scale_study.py
```

## 解释边界

孤立 QDQ 使用 ORT 参考值，未模拟上游误差、权重量化误差传播、TensorRT 融合与 tactic。即使更好的 R 大幅降低单 Tensor 误差，也不能写成“检测恢复”或“找到正式 Engine 唯一根因”。反过来，某个有限候选集下的 per-tensor 误差仍大，也不足以证明任何 per-tensor range 都无效。

本轮不做 MinMax Engine、校准顺序扰动实验或 Selective FP16。后续选择应依据本轮测量，而非预先指定结论。

## 702 的 oracle 泛化边界

702 的 per-channel oracle 在 calibration 的 Relative L2 为 0.00614，优于 per-tensor 的 0.00824；但 development 为 0.03721，反而差于 per-tensor 的 0.01798。

主要可见于通道 5/6：oracle 选择 R≈4.846/4.245，比全局 R≈6.122 更窄。在 development 上，这两通道的超界比例分别从约 0.238%/0.139% 增至 0.387%/0.384%，对应通道 Relative L2 从约 0.0393/0.0320 增至 0.0747/0.0895。

这说明 calibration-only 的逐通道目标并不保证开发集更优。它不推翻此前“当前 Entropy 的明显截断在 calibration 自身就存在”的结论；两者讨论的是不同问题：当前范围失配与重新选择范围后的尾部泛化。

## 验证记录

34 项模块 CPU 测试通过，包含 QDQ 舍入/网格/零通道、oracle 选择与 capture 来源锁不匹配的拒绝测试。独立只读审阅检查了数值实现和 calibration-only 选择；审阅指出的来源锁关联缺口已通过强制发布审计修复。

`source-audit.json` 连接 capture marker 与上游 input lock，并重新核验本轮来源哈希、per-tensor calibration 最小 SSE 与 oracle 不劣于所包含基线的约束。只有该审计通过后才生成 HTML 和摘要。直接执行分析脚本产生的中间 JSON 不应视为已通过发布审计。
