<!-- 本文说明RTMDet参考冻结与FP32/FP16部署验证，不将历史预测框当作完整GT。 -->
# RTMDet-Hand H0 / H1 / H2

## 范围和工程选择

本阶段使用285张校准原图和46张开发原图，258张最终验证原图不用于推理或调参。
校准原图包含43张历史零检测图；零检测不是人工确认无手。模型原件保持不变。

原始ONNX内含NonMaxSuppression，输出dets为FP32、labels为INT64，检测数量为数据依赖维度。
当前公共Builder/Runner支持FP32线性I/O，直接部署原件需要扩大runtime类型与输出分配范围。
本阶段选择保留原网络到bbox解码/分数输出，移除NMS之后的部分，NMS由模型模块C++执行。
公共runtime与Builder均未改动；不是把INT64标签静默转换为浮点。
单类别标签恒为0，C++业务输出为bbox和score。

派生图 `models/rtmdet_hand_pre_nms.onnx` 的输出：

| 名称 | 含义 | shape |
| --- | --- | --- |
| 1442 | 已解码xyxy，resize后像素坐标 | 1×2100×4 |
| 1415 | Sigmoid后手部概率 | 1×2100×1 |

保留节点和权重逐项与原图序列化比较一致。派生身份在reference JSON记录。
原ONNX仍是ORT标准答案，只有派生图送入TensorRT。

## H0：已核验的历史输入与输出契约

契约见 [rtmdet_hand_reference.json](../configs/rtmdet_hand_reference.json)。
输入固定batch=1、FP32、NCHW、320×320；不从RTMPose继承dynamic batch 1/2/4。

1. OpenCV读取BGR，不交换通道。
2. 比例r=min(320/H,320/W)，宽高乘r后向下取整，INTER_LINEAR缩放。
3. 图像置于左上角，右侧/下侧填充114。
4. 每通道 `(pixel-mean)/std`，不除255；mean=[103.53,116.28,123.675]，std=[57.375,57.12,58.395]。
5. 双精度归一化后转换FP32 NCHW，与历史rtmlib实现一致。

冻结时采用**实际历史ORT行为**。2026-11-16已补充[官方SDK颜色核验](official-color-verification.md)：
官方包内模型哈希完全相同，pipeline明确to_rgb=false，确认BGR及mean/std正确。
本次补充证据不修改reference哈希；训练源码仍未独立核验。

图内常数：preTopK=2100（全部候选）、score>0.05、NMS IoU>0.6时抑制、
每类最多200、最后最多100。业务筛选score>0.3；xyxy除以r，不clip。
原图末端加入的零分占位框会被业务阈值过滤，C++空输出直接返回空列表。
相同分数使用anchor索引稳定排序；跨后端完全相同分数下NMS排序不保证一致，
最终比较采用一对一框匹配，不能直接按输出序号逐元素比较。

331张预处理与历史rtmlib逐元素一致。46张开发图上，派生ORT加Python NMS与
原ONNX的业务框数量和坐标/分数一致（误差<1e-4），共55框。
报告：[h0-reference.json](../benchmarks/h0-reference.json)。
285个校准输入与46个开发输入保存为FP32原始二进制，各目录tensor_manifest.json记录shape和哈希。
目前仅准备输入，没有INT8校准执行，也未新增真实检测GT。

## H1 / H2：构建与验证方法

C++入口 [offline.cpp](../apps/offline.cpp) 调用公共 `edge::trt::buildEngine`、`Runner::inferNamed`。
FP32：FP16 OFF、TF32 OFF；FP16：FP16 ON、TF32 OFF；两者workspace均为2 GiB，静态batch1。
FP16允许TensorRT自然回退到FP32；不能仅凭开关称所有层均FP16。
构建日志、完整layer inspector及逐图输出保存到 `validation/h1-h2/`。

两个输入路径：冻结二进制→TRT，以及原图→C++预处理→TRT→C++ NMS。
检查C++输入与Python输入、两路径原始输出及Python/C++后处理。
ORT→TRT FP32、ORT→TRT FP16和TRT FP32→FP16分别统计。

检测匹配采用IoU>=0.5的一对一匹配，优先最大化匹配数，再最大化IoU。
报告匹配率、missing/extra、最小IoU、中心原图偏移/最长边归一化、宽高差、score差；
每anchor score跨0.3的数量另列，不能把它当作最终漏检数。
raw框/分数的MAE、RMSE、Max Abs仅诊断，不单独决定验收。

结果产生前定义的开发门槛（不是GT精度标准）：

| 版本 | missing / extra | 最小IoU | 最大score差 | 最大中心偏移 |
| --- | --- | --- | --- | --- |
| FP32 | 0 / 0 | >=0.999 | <=1e-4 | 记录 |
| FP16 | 0 / 0 | >=0.95 | <=0.02 | <=原图最长边1% |

旧55框来源于同一ORT模型，且仅被用户认可而非完整重标；不能据此计算可信的真实AP/Recall。
F0018-D001修正属于Pose ROI复核，未用其修改Detector标准答案或偷偷修正检测结果。

## 复现入口

```bash
cmake -S . -B build-shared -DEDGE_BUILD_RTMDET=ON -DEDGE_TRT_BUILD_BUILDER=ON
cmake --build build-shared -j4 --target rtmdet_offline rtmdet_reference_test
/home/ssd/anaconda3/envs/py38/bin/python tensorrt-rtmdet-hand/tests/test_reference.py
/home/ssd/anaconda3/envs/py38/bin/python tensorrt-rtmdet-hand/scripts/freeze_reference.py
/home/ssd/anaconda3/envs/py38/bin/python tensorrt-rtmdet-hand/scripts/run_stages.py
/home/ssd/anaconda3/envs/py38/bin/python tensorrt-rtmdet-hand/scripts/validate_stages.py
```

H0与构建脚本拒绝覆盖既有实验目录/engine。重复实验应显式换实验路径并保留旧记录。
GPU构建/推理必须有Jetson设备访问权限。构建由C++完成，Python仅编排和记录哈希。

### 阈值浮点边界说明

本版明确使用 `score_float32 > float32(0.3)`（C++为`0.3f`），与rtmlib数组筛选一致。
历史一次性hand_boxes生成脚本先将score转换为Python float再与double 0.3比较；
当score恰好等于float32(0.3)=0.30000001192092896时，历史scalar路径会保留，
本版则剔除。此精确边界不是逐位等价，已用测试冻结本版选择；46张开发图不存在该边界值，
因此本次55框数量不受影响。图内NMS的0.05/0.6直接沿用ONNX的FP32常数。

## 本次实测结果（2026-11-13）

H0、H1、H2实现与开发集自动一致性验证完成，FP32/FP16均通过预定义检测门槛。
人工视觉验收仍由用户完成，不以自动通过替代人工评审。

| 相对ORT FP32 | TRT FP32 | TRT FP16 |
| --- | ---: | ---: |
| 匹配率 | 1 | 1 |
| 漏框 | 0 | 0 |
| 多框 | 0 | 0 |
| 最小IoU | 0.99997738 | 0.99299913 |
| 最大中心偏移/原图px | 0.00084245238 | 0.12734546 |
| 最大score差 | 1.5497208e-05 | 0.002027154 |
| NMS前anchor阈值翻转数 | 0 | 1 |

两版均为55/55框匹配。Python/C++输入、tensor/image双路径raw输出、Python/C++后处理
最大差均为0。FP16的1次候选阈值翻转发生在DEV0012，未改变NMS后的最终框数量；
最小IoU发生在DEV0007。全部逐图匹配、宽高差及raw MAE/RMSE/Max Abs见
[机器可读报告](../benchmarks/h1-h2-consistency.json)。

[打开46张开发图人工对照页](../validation/h1-h2/review/index.html)。
展示原始ORT / TRT FP32 / TRT FP16，不对漏框或小框作人工补改。
例如DEV0018仍能看到历史偏小/重叠框；一致性通过并不代表这些框是真实最优框。

Inspector可见I/O格式统计：FP32为260个FP32层；FP16共252层，
其中240个FP16、7个FP32、5个混合格式层。这里按层输入/输出格式分类，
不承诺所有内部累加使用相同精度。完整摘要见[layer-precision.json](../benchmarks/layer-precision.json)。
FP16构建日志保留88项subnormal及39项小于最小subnormal的权重转换提示，
本次仍通过开发检测一致性门槛，不将这些提示直接视为精度失败原因。

7项Python测试与14项CTest通过，原有公共模块未改动。HTML资源与产物哈希检查通过。
派生图、TensorRT engine、输入张量、原始输出和图像按.gitignore本地保存，摘要与源码可提交。
两版engine身份：

- fp32：`e908910760aab429439dc50af8b9a559ce9223cf4f276c29b6b1b6d8138de9f3`
- fp16：`ef4bfb0d0157eeec50edff6646f5a0b6e932b665c7cebbbc35df0e261cef462a`
