<!-- 本文记录与本地ONNX哈希完全相同的官方SDK颜色契约证据。 -->
# RTMDet-Hand 官方颜色通道核验

2026-11-16 核验结论：**当前模型要求BGR通道顺序，现有实现正确，不需要交换RGB。**

官方包：
https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmdet_nano_8xb32-300e_hand-267f9c8f.zip

包内end2end.onnx与本地rtmdet_hand.onnx的SHA-256完全相同：
`568d3ea97a5b142488366b67e036b6a5cb0a1fef9087a710cb8e66b6979fbac2`。
同包pipeline.json的Normalize设置：

```json
{"to_rgb": false, "mean": [103.53, 116.28, 123.675], "std": [57.375, 57.12, 58.395]}
```

这直接确认了部署模型的官方颜色契约，证据不是根据分数高低或mean/std猜测。
OpenCV读取BGR后无需通道交换，随后使用现有归一化；不除255。
视频解码若已输出BGR可以直接进入当前预处理；若为RGB/NV12等须先显式转换到BGR。
RTMPose需要RGB是另一个模型的契约，不与RTMDet混用。

证据保存在[模型来源记录](../models/reference_provenance/archive_identity.json)及
[原始pipeline.json](../models/reference_provenance/pipeline.json)，deploy/detail元数据也完整保存。
训练配置没有独立取得/核验，不把SDK证明写成训练源码证明。

本次只核验颜色和Normalize参数，不主张整个SDK与本地resize/NMS逐位等价。
包中detail/pipeline的部分后处理参数与ONNX实际常数不同：例如pipeline nms_pre=1000，
原图中preTopK实际为2100；沿用H0从实际图核验的行为，不据元数据改写后处理。

现有reference JSON保持原哈希以维持H0/H1/H2追溯，原文件里的
`official_training_contract_verified=false`及初始模型清单的未核验标记是冻结时的历史记录。
本文件和archive_identity.json作为后续官方SDK颜色核验的补充证据。
本次没有修改预处理、输入张量、ONNX、engine或既有数值报告，无需因颜色通道重建。
