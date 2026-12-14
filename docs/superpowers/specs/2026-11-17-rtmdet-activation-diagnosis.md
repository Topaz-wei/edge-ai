<!-- H3.1-B设计：以本地ONNX真实节点定位中间误差，正式资产保持冻结。 -->
# RTMDet H3.1-B 中间Activation诊断设计

## 目标与边界

沿用用户提出的中间输出暴露方案，对ORT FP32 / TRT FP32 / TRT FP16 / TRT INT8比较模块边界Activation，寻找首次可观测的明显偏离区间。不是证明原始engine某层存在因果错误。

使用冻结开发集46张；第一轮先跑H3.1-A选出的8张代表图检查输出、资源和观测扰动，再扩至46张。INT8校准只消费285张冻结校准张量，顺序不变。258张validation不使用。暂不做MinMax、选择性FP16或性能验收。

## 方法与取舍

采用用户建议的独立ONNX添加graph output：ORT与TensorRT可以观察同一命名Tensor，兼容现有C++ Builder/Runner。一次导出粗粒度边界，减少多次构建；如果最终输出偏移表明观测明显改变原始行为，再缩小观测集合。后者是有条件后续实验，不预先批量构建。

不使用新版本TensorRT调试接口，不把Inspector当Activation数值来源。原始ONNX、engine、cache均不覆盖。诊断INT8使用独立新cache，不复用原始H3的cache。

## 本地图核验

来源：`tensorrt-rtmdet-hand/models/rtmdet_hand_pre_nms.onnx`，SHA256 `1d067e6e9a3155ae7d0aea48be22fd8c0d784f839024922ff4c6fe3190f87461`。
通过ONNX shape inference、生产者/消费者及保留的stage/head权重名核验。下表模块名用于解释拓扑，不假设是原始ONNX名称。

| 位置 | Tensor | Shape | 生产者/连接证据 |
| --- | --- | --- | --- |
| Backbone stage1结束 | 752 | 1×32×80×80 | Mul_41；stage1 attention后，Conv_42下采样前 |
| Backbone stage2结束 | 811 | 1×64×40×40 | Mul_87；stage2 attention后，Conv_88前 |
| Backbone stage3结束 | 870 | 1×128×20×20 | Mul_133；stage3 attention后，Conv_134前；还连接Neck concat |
| Backbone stage4结束 | 923 | 1×256×10×10 | Mul_175；stage4 attention后，Conv_176前 |
| 40×40共享Head入口 | 1085 | 1×64×40×40 | Mul_294；连接分类Conv_307与回归Conv_320 |
| 20×20共享Head入口 | 1093 | 1×64×20×20 | Mul_300；连接分类Conv_335与回归Conv_348 |
| 10×10共享Head入口 | 1101 | 1×64×10×10 | Mul_306；连接分类Conv_363与回归Conv_376 |
| 分类logits，三个尺度 | 1118 / 1154 / 1190 | 1×1×40×40 / 20×20 / 10×10 | Conv_319 / Conv_347 / Conv_375，rtm_cls权重 |
| 回归原始输出，三个尺度 | 1135 / 1171 / 1207 | 1×4×40×40 / 20×20 / 10×10 | Conv_332 / Conv_360 / Conv_388，rtm_reg权重；在后续scale Mul之前 |

合计13个中间输出。分类/回归共用入口只导出一次。另保留最终1442 Bbox与1415 Score，共15个输出。必须从图验证入口消费者与Tensor形状，不靠手工别名匹配。

## 构建与数据隔离

独立`validation/h3-activation/`保存派生模型、配置、审计、engine、cache、Inspector、日志和raw数据；正式模型目录不新增替代模型。

公共C++ Builder，Workspace=2 GiB，TF32=OFF，静态输入[1,3,320,320]，FP32 I/O；FP32模式关闭FP16/INT8，FP16模式关闭INT8，INT8模式沿用H3的FP16 fallback ON及EntropyCalibrator2。模型专用calibrator仍复用RTMDet模块。

保存来源模型、reference、输入顺序、每个tensor、诊断ONNX、engine、cache、执行文件和分析代码哈希。已有结果拒绝覆盖，部分失败不能写完成标记。

## 指标与可信度

每个样本、每个输出报告MAE、RMSE、Max Abs、Relative L2、Cosine、双方min/max/mean/std及非有限数量。FP64统计，shape不一致直接拒绝；零范数返回显式未定义状态，不补成cosine=1。汇总报告逐样本分位数，避免大尺度特征淹没小尺度结果。

额外比较TRT INT8对TRT FP32；ORT对TRT FP32检验框架转换差异。导出的中间输出需保持FP32，不代表内部计算使用FP32，需记录Inspector实际精度。

每种诊断精度的最终Bbox/Score与该精度原始engine历史输出比较，并复用正式0.3阈值后处理比较框数量/匹配。ORT诊断最终输出也与原始ORT比较。报告观测扰动与诊断engine的退化程度，不通过调整正式阈值隐藏变化。

“最先失真”仅表示所选观测点中最早出现明显误差的区间。Neck含并行与融合路径，不能把P3/P4/P5简单解释为顺序执行的三个模块。单次Cosine降低不能直接判定敏感层，也不能直接决定fallback。
