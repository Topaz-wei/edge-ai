<!-- H3.1-C首批单点Pilot：中间误差必须与同精度末端观测扰动共同解释。 -->
# H3.1-C：1521 / 702 / 752 单点Pilot

## 强制解释条件

每个观测点独立导出ONNX，保留最终`1442`/`1415`，增加且仅增加一个中间Tensor。每点分别构建FP32、FP16、INT8，共9个诊断engine。

必须同时报告：

1. 中间Tensor相对ORT的MAE、RMSE、Max Abs、Relative L2、Cosine、双方min/max/mean/std。
2. 最终Bbox与Score相对**同精度原始engine**的MAE、RMSE、Max Abs，以及检测数量、missing/extra。
3. Inspector首层卷积/激活融合结构与原engine的对照。

中间误差大但末端扰动小可提高定位线索的可信度，不能证明原始内部路径相同。末端扰动大时不能直接归因，无论中间误差大小。不同诊断engine的Relative L2不能相减解释为局部算子误差。

1521位于原始Conv_0+SiLU融合内部；702处在该融合输出边界，也不能预设无扰动。752用于检查单点能否复现H3.1-B粗定位结果。真实连接见[计算图](h3-stem-stage1-graph.md)。

## 数据、构建与隔离

使用H3.1-A固定选择的8张开发图，正式阈值0.3。每个INT8均重新消费285个冻结校准张量，独立cache，顺序不变。2 GiB workspace、TF32 OFF、静态batch1、FP32 I/O，INT8允许FP16 fallback。

不修改原始ONNX/engine/cache，不使用258张validation。Pilot后才判断是否扩展46图；脚本不会自动扩展。

代码入口：

- [单点准备和采集](../scripts/single_probe.py)：ONNX shape/输出检查、锁定来源、ORT采集、调用已验证的C++ `rtmdet_probe`、完成记录与失败日志保护。
- [C++入口](../apps/activation_probe.cpp)：复用公共Builder/Runner和模型专用calibrator，本轮未修改。
- [单点分析](../scripts/analyze_single_probe.py)：同精度扰动与ORT中间误差分别保存，Inspector融合证据与完整逐图统计。

原始数据位于`validation/h3-single-probes/<Tensor>/`，每点的`pilot.json`记录shape和输入身份。只有完成记录且所有哈希通过的阶段可以跳过。失败日志和产物不会被重试覆盖。

```bash
# 首次准备；已有目录拒绝覆盖。
/home/ssd/anaconda3/envs/py38/bin/python tensorrt-rtmdet-hand/scripts/single_probe.py prepare
/home/ssd/anaconda3/envs/py38/bin/python tensorrt-rtmdet-hand/scripts/single_probe.py ort
# 顺序执行9次构建/Pilot，或者将all换成例如1521 int8执行单个阶段。
/home/ssd/anaconda3/envs/py38/bin/python tensorrt-rtmdet-hand/scripts/single_probe.py all
/home/ssd/anaconda3/envs/py38/bin/python tensorrt-rtmdet-hand/scripts/analyze_single_probe.py
```

## Pilot结果（2026-11-18）

3个独立ONNX、9个诊断engine及各8图Pilot均完成；每点ORT最终输出与原始ORT逐元素一致。8图中ORT与原始FP32/FP16共10个框，原始INT8为0框。

### INT8中间误差与末端扰动必须一起看

中间指标是8图逐图中位数；末端Max Abs为8图全部候选中的最大绝对差，Bbox单位为320×320输入像素。末端基线为原始INT8 engine，不是ORT。

| 单点 | 中间Relative L2 | 中间Cosine | Bbox Max Abs | Score Max Abs | 原始→诊断框数 |
| --- | ---: | ---: | ---: | ---: | --- |
| 1521 | 0 | 1 | 27.143127 | 0.097765535 | 0→0 |
| 702 | 0.0060894612 | 0.99998148 | 29.143402 | 0.10031384 | 0→0 |
| 752 | 0.60692622 | 0.8089208 | 35.731575 | 0.16009277 | 0→0 |

三个点相对原始INT8的missing/extra均为0/0，因为原始与诊断都是0框；相对ORT则均missing=10、extra=0。**这不等于无观测扰动**：raw输出仍有27～36输入像素的最大坐标变化和约0.10～0.16的最大分数变化。

### 1521：零误差不能证明原始首层INT8正常

诊断INT8的1521在8图上与ORT逐元素一致，MAE/RMSE/Max Abs均为0，Cosine为1。该点的FP32和FP16诊断也逐元素一致。

但Inspector显示执行结构已经改变：

- 原始INT8：FP32 input先重格式化为INT8，随后`Conv_0 + PWN(PWN(Sigmoid_1), Mul_2)`作为融合单元，输出702为INT8格式。
- 1521诊断：`Conv_0`成为单独层，可见输入/输出都是FP32；随后独立的`PWN(PWN(Sigmoid_1), Mul_2)`也采用FP32可见I/O。

这是高侵入性观测：被观察的路径已经不再保持原始的INT8融合结构。I/O格式不能独立证明所有内部算术精度，但与逐元素一致的结果共同说明，不能把这次“零误差”解释成原始INT8卷积零误差；FP16开关也不意味着这个被观察卷积一定执行了FP16。

### 702：即使观察融合出口，也会拆开融合

702诊断仍出现INT8输入重格式化，但格式变为four-wide channel vectorized；Conv_0单独输出FP32的1521，后面的Sigmoid/Mul为独立FP32可见I/O，并输出FP32的702。

因此，702虽然位于原始融合出口，本次暴露仍改变了融合结构和布局。它的Relative L2约0.00609、Cosine约0.999981，只能说明这个诊断图在该位置接近ORT，不能据此排除原始首层融合或702后量化路径的问题。

### 752：Stage 1失真在单点观测中复现

752单点的INT8 Relative L2中位数约0.606926、Cosine约0.808921。Inspector中首层仍保持原始的Conv_0+SiLU融合及INT8可见I/O结构。

额外对同一8图进行逐元素复核：752单点INT8的中间输出，与H3.1-B多点诊断的752输出完全一致，Max Abs=0。这加强了“Stage 1末端失真在两种诊断图中复现”的证据。它仍不证明原始engine的752必然相同，因为单点engine最终输出依然受到明显扰动。

### FP32/FP16对照

| 单点 | 精度 | 中间Relative L2中位数 | 最终Bbox Max Abs | 最终Score Max Abs | 同精度原始→诊断框数 |
| --- | --- | ---: | ---: | ---: | --- |
| 1521 | fp32 | 0 | 0.00016784668 | 1.3411045e-06 | 10→10 |
| 1521 | fp16 | 0 | 1 | 0.012709022 | 10→10 |
| 702 | fp32 | 2.1060757e-06 | 0.00018310547 | 1.1026859e-06 | 10→10 |
| 702 | fp16 | 2.1060757e-06 | 2.25 | 0.015958935 | 10→10 |
| 752 | fp32 | 1.4105343e-05 | 0.00021362305 | 1.7881393e-06 | 10→10 |
| 752 | fp16 | 0.0052912967 | 1.375 | 0.0059510469 | 10→10 |

FP32末端扰动很小。FP16各点末端检测仍匹配全部10个参考框，但raw输出仍存在变化；不能仅凭检测数量相同就说执行路径完全没有变化。

## 是否扩展46图

**本轮决定：三个点均暂不扩展，保留在8图Pilot。** 这是观测价值判断，不是修改正式精度验收门槛，也没有把某个新数值阈值作为模型验收标准。

| 单点 | 决定 | 理由 |
| --- | --- | --- |
| 1521 | 暂不扩展 | 融合拆开、可见FP32路径及显著末端扰动；扩大样本数不能消除测量本身的侵入性 |
| 702 | 暂不扩展 | 仍改变首层融合及布局，低中间误差不足以排除原路径问题 |
| 752 | 暂不扩展 | 已在8图复现粗定位，而且H3.1-B已有46图；当前更缺少因果辨别证据，而非更多相同末端样本 |

下一步可优先检查已保存的原始校准cache范围与早期ORT激活分布，并核验实际量化/融合边界。不能从1521、702、752不同engine的指标相减，推导首个卷积、SiLU或Stage 1的局部误差。本轮没有执行新的范围统计、MinMax或Selective FP16。

## 追溯与检查

三个INT8各重新消费285个张量；三个新cache与原H3的SHA256均为`0d38c7637cb28dfdb2b053e6407ed354830f34733d41e7da338d70794d7e813f`，不是复用旧cache。相同cache未阻止不同图优化带来的输出变化。

- [Pilot曲线与完整末端扰动表](../validation/h3-single-probes/review/index.html)。
- [逐图原始指标及Inspector融合对照JSON](../benchmarks/h3-single-probes.json)。包括所有MAE/RMSE/Max Abs、分布统计和两种检测匹配基线。
- 原始输出、9份Inspector、独立构建日志、模型/engine/cache及完成记录均保留在`validation/h3-single-probes/`，按现有忽略规则不提交大型资产。
- 24项Python测试通过；正式H0/H1/H2/H3资产核验、单点完成记录、原始输出及页面链接最终检查均已通过。
