<!-- 本文说明 RTMDet-Hand 初始资产来源、原图划分与尚未完成的参考契约。 -->
# RTMDet-Hand

本模块用于手部检测模型的部署与量化。模型与原图已准备，H0历史ORT行为契约已核验，
285个校准输入和46个开发输入已生成。H1/H2已使用公共C++ Builder构建FP32/FP16，46张开发图均通过检测一致性门槛，
详见[实施与验证说明](docs/h0-h2-deployment.md)；H3已完成首轮INT8+FP16 fallback构建与开发验证，但检测门槛未通过（46图零框）；最终validation尚未执行。

## 模型

入口：[models/rtmdet_hand.onnx](models/rtmdet_hand.onnx)，通过相对软链接引用
`../tensorrt-rtmpose-hand/models/rtmdet_hand.onnx`，不复制权重。
原始文件来自 vh3 项目：

```text
/home/ssd/code/vh3/src/py_algorithm/comfort_sensing_air_conditioner/data/weights/rtmdet_hand.onnx
```

SHA-256：`568d3ea97a5b142488366b67e036b6a5cb0a1fef9087a710cb8e66b6979fbac2`。
2026-11-16已通过官方SDK包内ONNX的完全相同哈希确认模型身份及BGR颜色契约，
见[官方颜色核验](docs/official-color-verification.md)。初始模型清单和冻结reference的旧状态保留作历史记录。

| Tensor | 数据类型 | ONNX 声明形状 |
| --- | --- | --- |
| input | FP32 | `[1,3,320,320]` |
| dets | FP32 | `[1,num_detections,5]` |
| labels | INT64 | `[1,num_detections]` |

ONNX checker 与 ORT CPU batch=1 零输入推理已通过，输出均有限。
首次零输入检查只证明可执行。H0进一步完成331张预处理一致性和46张真实开发图的ORT对照。
原件仍有符号输出维与INT64 labels；本次以预NMS派生图加模型专用C++ NMS部署，
没有扩大公共runtime I/O边界。原始资产记录见[模型清单](models/manifest.json)，
当前行为契约见[reference config](configs/rtmdet_hand_reference.json)。

## 数据集

沿用 RTMPose 已冻结的**原图采集组划分**，不使用手部裁剪、bbox 或姿态张量作检测输入。
一张原图是一个样本，包含此前检测器未检出手部的图片；零检测不等于无手GT。

| 集合 | 原图数 | 来源（comfort 表示 comfort_sensing_air_conditioner） |
| --- | ---: | --- |
| calibration | 285 | comfort/camera/calibration/v2/rgb：16；data_collect/10/images：66；data_collect/czq/images：203 |
| development | 46 | comfort/camera/calibration/rgb：46 |
| validation | 258 | comfort/data_collect/zbx/images：203；comfort/camera/calibration/v1/rgb：25；Thermal_Comfort_Algorithm：30 |

Thermal 的30张来自 camera/calibration 下 rgb（10）、v1_H/rgb（4）、v2_H/rgb（7）、
v3_H/rgb（7）、v1_H/t（2）。完整来源以 [datasets/split.json](datasets/split.json) 为准。
这保证原图ID和文件哈希不跨集合重复，不额外承诺人物或采集场次完全独立。

```text
datasets/
├── calibration_set/
│   ├── images/             # 平铺软链接：CAL0001.jpg ～ CAL0285.jpg
│   ├── manifest.jsonl      # 原始来源、当前路径、尺寸及SHA-256
│   └── image_order.txt     # 固定原图读取顺序
├── development_set/        # images/DEV0001.jpg ～ DEV0046.jpg
├── validation_set/         # images/VAL0001.jpg ～ VAL0258.jpg
├── split.json
└── verification.json
```

编号按冻结原图顺序生成，manifest 保留 sample_id、原始 image_id、文件名、采集组及来源哈希。
只改变链接名称和布局，不改变集合、内容或顺序；保留来源图片的文件扩展名。

顺序表中的路径相对 `tensorrt-rtmdet-hand/` 根目录。校准阶段只读取 calibration_set/image_order.txt，
不要递归读取整个 datasets。三组共589张，均可解码，589个文件哈希唯一。
目前没有人工检测框GT，历史RTMDet预测不能作为独立真实标注。
validation本轮只做导入/完整性检查，未运行模型或据其调参。

模型和图片软链接依赖仓库现有 RTMPose 本地资产；单独复制本目录不能获得完整二进制数据。
链接及大型资产不提交Git，元数据和准备脚本可提交。换机器须先恢复来源资产，再运行：

```bash
/home/ssd/anaconda3/envs/py38/bin/python tensorrt-rtmdet-hand/scripts/prepare_assets.py
```

脚本核对导入哈希、集合隔离与图片解码；已有链接必须指向预期来源，否则拒绝覆盖。
重复运行会重建清单和检查报告，不修改来源文件。

## 阶段入口

[H0/H1/H2实施与验证说明](docs/h0-h2-deployment.md)列出契约、构建命令、检测框匹配与验收口径。
[完整流水线v3规划](docs/pipeline-v3.md)记录H3到H6范围与RTMPose阶段性收口。
本次冻结BGR/320×320/右下padding的历史路径，不能套用RTMPose的RGB/256×256/affine。

准备脚本 `prepare_assets.py` 仅重建原图资产清单；生成输入使用 `freeze_reference.py`。
生成的tensors目录为FP32 NCHW原始二进制，按tensor_manifest.json读取，不是NPY。

[打开ORT / TRT FP32 / TRT FP16开发集对照页](validation/h1-h2/review/index.html)。

H3详情见[INT8 PTQ报告](docs/h3-int8.md)，[四精度开发图对照](validation/h3-int8/review/index.html)。
本轮INT8仅为失败实验基线，不作为可接受部署版本。

[H3分类/回归分支诊断](docs/h3-branch-analysis.md)：9张校准图抽查、46张开发图统计及[17张代表图可视化](validation/h3-branch-analysis/review/index.html)。

[H3.1-B 中间Activation定位](docs/h3-activation.md)：四精度46图已完成；诊断图Stage 1已明显失真，存在观测扰动，尚未定位具体原始engine敏感层。[查看曲线与指标](validation/h3-activation/review/index.html)。

[H3.1-C 单点Pilot](docs/h3-single-probes.md)：9个engine与8图Pilot完成；1521/702拆开首层融合，752复现粗定位，三个点均有末端扰动，暂不扩展46图。[查看指标页面](validation/h3-single-probes/review/index.html)。

[H3.2 模型结构与Activation/Range分析](docs/h3-range-analysis.md)：285校准＋46开发全量统计，重点发现Stem早期cache范围不匹配。[分布与通道范围可视化](validation/h3-range/review/index.html)。

[H3.2-B Scale Study](docs/h3-scale-study.md)：五个早期 INT8 边界的完整元素 range sweep、per-channel oracle 和五个卷积的 weight QDQ；所有范围仅由 calibration 选择。[误差曲线与通道对照](validation/h3-scale-study/review/index.html)。未构建新 Engine，不能视为检测精度已恢复。

[MinMax INT8 对照](docs/h3-minmax.md)：相同285校准输入与46开发图，检测从Entropy的0框恢复到21框（匹配17、缺失38、额外4），原数值门槛仍未通过。[46图评审](validation/h3-minmax/review/index.html)。

[H3.2-C2 全网络 Range Audit](docs/h3-network-range-audit.md)：128个可映射INT8边界，calibration-only MSE选参、development固定验证、五个残余误差重点oracle；未构建Engine。[可筛选排行榜与逐Tensor图](experiments/h3_2_c2_range_audit/index.html)。

[H3.2-D1/D2 真实范围干预](docs/h3-range-intervention.md)已完成：D1 保留零检测；D2 MSE Range 得到 26 框、21/55 匹配，仍缺失 34、多出 5，原门槛 FAIL。128 个范围均成功设置，但 D2 实际可见 INT8 目标为 127 个，`1524` 为 FP32。[46 图对照评审](experiments/h3_2_d_range_intervention/review/index.html)。未替换部署候选，未使用 Final Validation。

[模块级 Selective FP16](docs/h3-selective-fp16.md) 已完成。D2 重建匹配22/55，Stem＋Stage1 回退50/55，完整 Backbone 回退55/55但额外3框，混合精度均未通过。FP16 控制组通过。

[端到端 ONNX QDQ 敏感性分析](docs/h3-qdq-sensitivity.md)已完成，710 和 752 为优先验证候选。

[F1～F3 真实 Engine 局部回退](docs/h3-selective-fp16.md)已完成。联合保护 710 和 752 后匹配43/55，额外16框，未通过。

[G0～G3 逐段量化](docs/h3-selective-fp16.md)已完成。仅 Stage3 量化无漏框和多框，但11张图仍超差。

[H4.1 性能与 H4.2 标注规范](docs/h4.md) · [驾驶员双手审核页](experiments/h4/review.html)。计时和46图人工审核已完成。[复算指标](benchmarks/h4-reviewed.json)基于92个驾驶员手框。

[H4.1-C 精度约束消融](docs/h4.md#h41-c-精度约束消融2026-12-16)和[逐轮结果](benchmarks/h4-constraints.json)已完成，P1～P4 均未观察到相对原始 FP16 的吞吐提升。

[H4.1-D 深度卷积消融](docs/h4.md#h41-d-深度卷积消融2026-12-16)已完成。P5 的 16 个深度卷积均使用 INT8 权重，未获得稳定加速，驾驶员手框命中比 P3 少 17 个。[逐轮结果](benchmarks/h4-depthwise.json)

[H4.3 固定 RTMPose 联评](docs/h4.md#h43-固定-rtmpose-的下游稳定性2026-12-16)已完成。[59 组本地对照图](experiments/h4_pose/review/index.html)覆盖共同和新增命中的驾驶员手。

[H5.1 同帧双检测与手部姿态](docs/h5-offline.md)完成离线联调。RTMDet 使用未遮罩整帧，YOLO 的人框仅参与归属判断。
