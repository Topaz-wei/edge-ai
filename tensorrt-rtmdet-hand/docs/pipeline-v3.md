<!-- 本文记录从离线量化转向Person-Hand-Pose完整流水线的新阶段边界。 -->
# v3：Person → Hand → Pose 完整 TensorRT Pipeline

RTMPose FP32数值基线已通过。FP16与INT8（FP16 fallback）开发集数值门槛未通过，
但人工可视化认为业务效果可接受，作为候选继续推进。历史失败记录和门槛保留，
严格最终validation延后至完整视频流水线接入后；此决定不等于最终验收完成。

| 阶段 | 内容 |
| --- | --- |
| H0 | RTMDet历史ORT reference冻结，含整图预处理和NMS |
| H1 | 公共C++ Builder / runtime，TRT FP32开发对照 |
| H2 | TRT FP16开发对照及人工可视化 |
| H3 | 285个RTMDet整图输入首轮INT8+FP16 fallback已完成；46图零框，开发门槛未通过，见[H3报告](h3-int8.md) |
| H4 | 检测一致性、人工审核与固定Pose engine的下游稳定性 |
| H5 | YOLO Person / RTMDet Hand / RTMPose三级集成 |
| H6 | 最终视频validation及E2E FPS、P50/P95 |

第一版YOLO与RTMDet都读取同一原始帧；按person/hand框关联后，将手ROI送入Pose。
暂不将person crop作为RTMDet输入，以免同时改变输入分布和量化问题。
原RTMPose v2中的“RTMDet仅ORT离线生成框”是旧阶段边界，本模块开始独立部署RTMDet。
检测器不能仅以raw张量误差验收，需报告匹配框变化与下游关键点稳定性。
已有reviewed bbox不是完整GT，不能直接宣称真实AP50或真实Recall。
