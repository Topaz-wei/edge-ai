<!-- H3.2-C2：全网络可映射量化边界审计，所有结果均为孤立参考 activation 的离线 QDQ。 -->
# H3.2-C2 全网络范围审计与 MSE-selected Per-tensor Scale

本轮已完成 **128 个可审计 INT8 逻辑边界**的完整 calibration/development 分析，并导出 MSE-selected range。没有重建或修改 Engine，没有使用最终 validation，也没有应用这些范围。

## 结果入口

- [可筛选、排序的可视化页面](../experiments/h3_2_c2_range_audit/index.html)
- [三份排行榜总览图](../experiments/h3_2_c2_range_audit/figures/rankings.png)
- [完整实验报告](../experiments/h3_2_c2_range_audit/report.md)
- [Tensor 清单](../experiments/h3_2_c2_range_audit/tensor_inventory.json) / [Inspector 映射证据](../experiments/h3_2_c2_range_audit/tensor_mapping.json)
- [选定范围及来源哈希](../experiments/h3_2_c2_range_audit/sweep/selected_ranges.json)
- [Entropy误差榜](../experiments/h3_2_c2_range_audit/rankings/entropy_error.csv) / [优化收益榜](../experiments/h3_2_c2_range_audit/rankings/optimization_gain.csv) / [残余误差榜](../experiments/h3_2_c2_range_audit/rankings/residual_error.csv)
- 可入库摘要：`benchmarks/h3-network-range-audit.json`。

## 审计覆盖了什么

```text
Input
  → Stem
  → Backbone Stage1 → Stage2 → Stage3 → Stage4
  → 双向多尺度 Neck
  → 三个并行尺度的分类 / 回归 Head
  → Score / Bbox
```

上述模块按已核验的 ONNX 出口 landmark 分组；并行分支不能按绘图顺序理解成串行误差传播链。详细结构参考 [Stem/Stage1 计算图](h3-stem-stage1-graph.md) 和 [前轮分布分析](h3-range-analysis.md)。

| ONNX activation 状态 | 数量 | 处理 |
| --- | ---: | --- |
| Confirmed INT8 | 128 | 全部完成统计、候选搜索与 development 验证 |
| Non-INT8 | 11 | 列出证据，不执行 INT8 range sweep |
| Unresolved | 277 | 保留清单；融合、名称或格式证据不足，不猜测 |
| 合计 | 416 | 不包含权重 initializer |

原 cache 有 425 个条目，Inspector 有 146 个运行时 Tensor 名称。运行时名称、cache 条目与 ONNX activation 不是同一计数口径，所以不能用它们相除后宣称覆盖全部内部 INT8 运算。

名称直接匹配之外，仅接受没有歧义、形状与完整 ONNX Tensor 一致的单输入单输出 Reformat 关联。特别是 Inspector 的 Concat 部分写入可能复用目标名称：局部 `[1,16,80,80]` 的 `744` 不能当成完整 `[1,32,80,80]` 的 `744`。初版映射草稿因此被废弃，当前正式清单已收紧并通过回归测试。原 Entropy 中的 `743` 保持 Non-INT8；它在 MinMax Engine 的状态另行记录，不能混入 Entropy 基线的覆盖率。

## MSE-selected scale 实际怎样选择

数据为冻结的 285 张 calibration 与 46 张 development。每组最多暴露8个 ORT 输出，保存独立诊断 ONNX。每组在全部331张图上的最终 Score/Bbox 均与冻结参考逐元素一致。

计算目标：

```text
scale = R / 127
q = round_to_even(clip(x / scale, -128, 127))
y = q × scale
MSE(R) = sum((y - x)²) / 元素数
```

对同一个 Tensor，元素数和参考能量不变，最小化 SSE、MSE、RMSE、Relative L2 会得到同一候选。Cosine、MAE、development 结果均不参与本轮选参。

为了避免全网络无差别精确搜索，采用两阶段方法：

1. **全量统计与筛选。** 使用65536-bin直方图累计全部元素的计数、一阶矩、二阶矩；测试当前Entropy、MinMax cache、AbsMax、绝对值P99/P99.9/P99.99/P99.999和32点对数网格。分位数和直方图QDQ是近似值，报告明确标记。
2. **精确复核与选择。** 取直方图calibration SSE前5候选，同时强制加入Entropy、MinMax cache、AbsMax和前轮已知的五个最佳范围，对完整activation进行FP64逐元素QDQ。只按calibration精确SSE选择最小者，然后固定到development评价。

因此这里的MSE-selected是**精确复核候选中的最优**，不是连续范围全局最优，也不是全部候选都经过精确计算。直方图筛选可能遗漏更优候选；已复核候选的近似误差记录在完整报告中。

原始activation按组保存和清理，仅保留残余误差最高的五个Tensor用于oracle，不在内存或磁盘长期保存全网络所有原始数组。

## 整体观察

| 逐 Tensor Relative L2 中位数 | Entropy | MSE-selected |
| --- | ---: | ---: |
| Calibration | 0.05745 | 0.01859 |
| Development | 0.06876 | 0.02164 |

Development中，117个边界改善、8个变差、3个不变。没有根据这些结果回头改选范围。

为便于描述，使用两组明确的统计筛选口径：

- **67个边界**满足当前Entropy RelL2≥0.05且MSE候选改善≥2倍。
- **26个边界**满足当前Entropy RelL2≤0.02且MSE候选改善<1.25倍。

它们是描述性分组，**不是新的精度验收门槛**。前者提示范围调整机会跨越多个模块；后者说明不能认为所有Entropy范围都需要改动。

这支持继续研究统一的离线MSE选参策略，而非仅局限于Stem五个Tensor。不过Entropy和MSE优化目标不同；MSE更小既不能证明Entropy实现有bug，也不能直接保证检测效果更好。

## 残余误差与 Oracle

只按calibration MSE-selected残余RelL2选前五个Tensor，执行逐通道精确候选搜索：

| Tensor | Cal per-tensor | Cal oracle | Dev per-tensor | Dev oracle |
| --- | ---: | ---: | ---: | ---: |
| 803 | 0.07788 | 0.02181 | 0.06513 | 0.02893 |
| 862 | 0.05703 | 0.01675 | 0.06066 | 0.01957 |
| 915 | 0.05008 | 0.01246 | 0.05225 | 0.02907 |
| 949 | 0.04813 | 0.01629 | 0.08171 | 0.02047 |
| 1039 | 0.04488 | 0.01260 | 0.04480 | 0.01277 |

逐通道范围进一步降低了这些位置的孤立误差，说明通道间范围差异仍值得研究。但oracle不是当前隐式INT8 activation可直接部署的模式，这些位置也不能直接命名为“检测精度敏感层”。

## 产物身份与后续边界

`selected_ranges.json` 包含每个Tensor的R、scale、对称dynamic range、候选来源、cal/dev误差，以及manifest和执行代码锁的哈希，`applied_to_engine` 为 false。

最终发布检查核验：来源文件、独立诊断图、capture与统计之间的原始数组哈希、完整目标清单、calibration最小SSE选择以及oracle不劣于包含的per-tensor基线。原始数组被清理的项仍保留采集与统计双方一致的内容哈希。

后续若构建统一MSE范围Engine，需要重新验证解析后Tensor名称、实际INT8边界、融合和最终检测结果；多个范围同时改变还会改变下游实际activation分布。本轮孤立QDQ没有模拟这种误差传播。

MinMax真实Engine实验已完成且仍FAIL，见 [MinMax对照](h3-minmax.md)。本轮没有重复该实验，也没有执行C1或下一阶段Engine干预。

## 实现与复现

- [清单与映射](../scripts/network_range_inventory.py)
- [流式统计及直方图筛选](../scripts/network_range_metrics.py)
- [分组采集、精确MSE选参和oracle](../scripts/run_network_range_audit.py)
- [精确QDQ指标](../scripts/scale_study_metrics.py)
- [报告与可视化](../scripts/report_network_range_audit.py)

```bash
# 首次生成清单；已有manifest时拒绝覆盖。
/home/ssd/anaconda3/envs/py38/bin/python tensorrt-rtmdet-hand/scripts/network_range_inventory.py
# 在来源和代码身份一致时继续计算。
OPENBLAS_NUM_THREADS=1 /home/ssd/anaconda3/envs/py38/bin/python tensorrt-rtmdet-hand/scripts/run_network_range_audit.py
OPENBLAS_NUM_THREADS=1 /home/ssd/anaconda3/envs/py38/bin/python tensorrt-rtmdet-hand/scripts/report_network_range_audit.py
```

## 最终核验（2026-12-14）

40项模块CPU测试通过，`git diff --check`通过。来源manifest、计算代码锁、128个边界结果、5个oracle、selected range、报告和129张图的哈希核验通过，HTML本地引用均存在。已检查排行榜图与逐Tensor图；分布图按概率密度归一化，避免calibration/development各自bin宽不同带来的视觉比例偏差。

本轮未执行git提交。正式ONNX、Entropy/MinMax Engine及cache均通过来源哈希核验，未被修改。
