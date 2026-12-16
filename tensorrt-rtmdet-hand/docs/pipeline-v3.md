<!-- 本文记录从离线量化转向Person-Hand-Pose完整流水线的新阶段边界。 -->
# v3：同帧双检测、手部姿态与人手关联

RTMPose FP32数值基线已通过。FP16与INT8（FP16 fallback）开发集数值门槛未通过，
但人工可视化认为业务效果可接受，作为候选继续推进。历史失败记录和门槛保留，
严格最终validation延后至完整视频流水线接入后；此决定不等于最终验收完成。

| 阶段 | 内容 |
| --- | --- |
| H0 | RTMDet历史ORT reference冻结，含整图预处理和NMS |
| H1 | 公共C++ Builder / runtime，TRT FP32开发对照 |
| H2 | TRT FP16开发对照及人工可视化 |
| H3 | 285个RTMDet整图输入首轮INT8+FP16 fallback已完成；46图零框，开发门槛未通过，见[H3报告](h3-int8.md) |
| H3.1-A | Score/Bbox独立诊断完成，两条输出均失真，见[分支报告](h3-branch-analysis.md) |
| H3.1-B | 46图四精度中间Activation诊断完成；Stage 1末端已明显偏离，但诊断图存在观测扰动，尚未确定原始engine具体敏感层，见[Activation报告](h3-activation.md) |
| H4 | 检测一致性、人工审核与固定Pose engine的下游稳定性 |
| H5 | [同帧双检测与手部姿态离线集成](h5-offline.md)，人手关联不阻断 Pose |
| H6 | 最终视频validation及E2E FPS、P50/P95 |

YOLO 与 RTMDet 各自读取同一完整业务帧。RTMPose 按手框从原帧裁剪，人框只参与归属判断。
暂不将person crop作为RTMDet输入，以免同时改变输入分布和量化问题。
原RTMPose v2中的“RTMDet仅ORT离线生成框”是旧阶段边界，本模块开始独立部署RTMDet。
检测器不能仅以raw张量误差验收，需报告匹配框变化与下游关键点稳定性。
已有reviewed bbox不是完整GT，不能直接宣称真实AP50或真实Recall。

H3.1-C已完成[三个单点、9个engine及8图Pilot](h3-single-probes.md)：所有单点均需保留观测扰动限制；1521/702改变首层融合，752复现粗定位，暂不扩展46图。

H3.2已完成[只读量化范围与参考激活分布分析](h3-range-analysis.md)，该阶段未改动正式engine；后续校准算法与范围干预结果见下文。

H3.2-B 已完成[离线 Scale Study](h3-scale-study.md)：最佳有限候选 per-tensor range 明显改善孤立 activation QDQ；该阶段不包含真实 Engine 干预。

MinMax 校准算法对照已完成：[实验报告](h3-minmax.md)。Score/Bbox 明显改善但门槛仍 FAIL，未替换部署候选。

H3.2-C2 已完成 [全网络范围审计与 MSE-selected scale](h3-network-range-audit.md)：128个可映射逻辑INT8边界，该阶段只导出范围配置。C1已跳过。

H3.2-D1/D2 已完成 [真实 Engine 范围干预](h3-range-intervention.md)：公共 C++ Builder 复用原 Entropy cache，D1 原范围对照仍为零框；D2 MSE 范围为 26 框、21/55 匹配（MinMax 为 17/55），原精度门槛仍 FAIL。双路径与来源核验通过；D2 中 `1524` 最终呈 FP32 边界，不能声称 128 个目标均实际使用 INT8。D3/D4、性能测试与 Final Validation 尚未执行，历史部署候选不变。

[模块级 Selective FP16](h3-selective-fp16.md) 已完成。D2 重建匹配22/55，Stem＋Stage1 回退50/55，完整 Backbone 回退55/55但额外3框，混合精度均未通过。FP16 控制组通过。

[H4.3 固定 RTMPose 联评](h4.md#h43-固定-rtmpose-的下游稳定性2026-12-16)已完成。H5 建议先用原始 FP16 检测器集成，保留 P0 作为召回对照。
