<!-- 本文记录C2范围配置在真实TensorRT Engine中的D1/D2干预、构建扰动和开发集结果。 -->
# H3.2-D1 / D2：真实 Engine Range Intervention

D1、D2 已完成构建、46 张开发图双路径推理、来源核验、Inspector 分析和可视化。**D2 改善了实际检测，但原精度门槛仍 FAIL；未替换部署候选。**

- [46 图六列对照评审页](../experiments/h3_2_d_range_intervention/review/index.html)
- [结果对照图](../experiments/h3_2_d_range_intervention/figures/comparison.png)
- [机器可读完整指标](../benchmarks/h3-range-intervention.json)

人工可视化评审尚未进行。本实验不自动延伸到 D3/D4 或 Final Validation。

## 实验条件

| 项目 | 两轮共同设置 |
| --- | --- |
| 模型 | 原 `models/rtmdet_hand_pre_nms.onnx`，不增加中间输出 |
| Builder | 公共 `edge_trt_builder`，独立 `build-range` 构建目录 |
| 输入 / 输出 | FP32 `[1,3,320,320]`；`1442` Bbox、`1415` Score |
| 精度 | INT8 ON，FP16 fallback ON，TF32 OFF |
| Workspace | 2 GiB |
| 校准 | `IInt8EntropyCalibrator2`，严格复用原 H3 Entropy cache |
| 原校准来源 | 285 张，重新核验数据身份；本轮实际读取新 batch 为 0 |
| 目标 | C2 的同一批 128 个可映射逻辑 Tensor |
| D1 | 原 cache 的 `R = 127 × scale` |
| D2 | C2 `selected_ranges.json` 的 Calibration MSE-selected R |
| 开发验证 | 同一 46 张，frozen tensor / raw image 两条 C++ 路径 |
| 隔离项 | 258 张 Final Validation 未使用；未执行 D3/D4、性能测试或部署替换 |

D1/D2 的 JSON 配置只在 `ranges[].R` 上不同。未通过层精度约束把 416 个 ONNX Tensor 强行设为 INT8；其余位置继续由原 cache 和 TensorRT 决定。
MSE-selected 仍是有限候选中按 Calibration 精确 SSE 选择的范围，Development 没有参与选参。

## 构建实现与范围审计

公共 [builder.hpp](../../trt-runtime/include/edge/trt/builder.hpp) / [builder.cpp](../../trt-runtime/src/builder.cpp) 新增默认空的 `configureNetwork` 同步回调，在 ONNX 解析后、I/O 契约核验前执行。
具体 Range 策略在 RTMDet 的 [build_range_intervention.cpp](../apps/build_range_intervention.cpp)，公共模块不读取模型专用 JSON、不管理校准数据。

模型入口逐项执行：

1. 枚举解析网络的输入、每层输入与输出，以名称建立 `ITensor*` 集合。
2. 要求 128 个名称分别唯一匹配，且 shape、FP32 类型符合 C2 清单。
3. 检查不同逻辑目标不会重复配置同一指针；已有动态范围冲突时拒绝继续。
4. 调用 `setDynamicRange(-R, R)`，检查返回值、`dynamicRangeIsSet()` 与 min/max 读回值。
5. 保存 `range-application.json`。C++ 接口使用 FP32 R，记录由 JSON double 到 float 的舍入量。
6. 构建后保存完整 Inspector，按同名同形 Tensor 或可证明的完整 Reformat 别名重新核验 INT8 边界。

Concat 的局部写入不能当作完整逻辑 Tensor，也不通过猜测融合内部名称扩大覆盖范围。
Inspector 的类型计数表示可见输入输出格式；它不暴露所有内部运算精度和有效 scale，不能把设置成功写成“所有内部量化范围均已逐项验证”。

Cache-only 校准器只返回原 cache 字节。若 TensorRT 请求校准 batch、写出新 cache 或没有读取 cache，实验不接受；不会静默重新校准。
原 cache、原 Engine 和原 ONNX 不覆盖。历史 Builder 源码在改动前保存到实验目录的 `source_before/`，以历史哈希核验；历史来源锁不重写。

## 评估口径

[analyze_range_intervention.py](../scripts/analyze_range_intervention.py) 核验来源与原始结果哈希，并比较：

- ORT、TRT FP32、TRT FP16、原 Entropy、MinMax、D1、D2。
- 全部 96,600 个 anchor 的 Bbox / Score MAE、RMSE、Max Abs。
- 固定的 575 个 ORT Score > 0.3 前景 anchor：分数、Bbox 中心、宽高与四坐标误差。不依据 INT8 分数筛掉困难点。
- 冻结后处理的检测数量、IoU≥0.5 一对一匹配、Missing / Extra、匹配框 IoU、中心及分数偏移。
- D1 vs 原 Entropy、D2 vs D1 的原始输出及检测变化。
- Inspector 的融合层名称、I/O 格式、权重类型和 tactic 差异。

前景 Bbox 汇总的坐标单位是 **320×320 模型输入像素**；NMS 后匹配框的 `center_px` 是原图像素。
匹配数量是相对 ORT 的部署一致性，不是人工 GT Recall / Precision / AP。
正式门槛沿用原配置：Missing=0、Extra=0、最小 IoU≥0.95、匹配 Score 最大差≤0.02、中心归一化最大差≤0.01。不会因检测框恢复而放宽。

## D1：Identity Override 对照

D1 读取原 cache 两次，写 cache 0 次，请求新 batch 0 次。128 个范围均设置与读回成功，且无已有范围冲突；构建后 128 个目标仍可映射为 INT8 边界。

相对历史 Entropy，D1 仍为零检测；固定 ORT 前景平均 Score 为 0.006717，Bbox 中心平均误差为 15.0105 输入像素。
但 D1 并非原 Engine 的数值复制：Bbox Max Abs=29.0726 输入像素，Score Max Abs=0.0790762。
执行层由 162 变为 167，出现 Reformat 与 tactic 变化，因此不能把 D1 与历史 Engine 的差异归因于单一因素。

128 个 JSON R 转为接口 FP32 后，最大相对舍入约 `5.43e-8`。这是数值记录，不证明它导致了上述输出变化。
D1 与历史 Engine 的 161 个同名执行层中，85 个层至少一项已比较字段变化；79 个 `TacticValue`、58 个 `TacticName` 变化，新增 6 个、删除 1 个层名，均为 Reformat 名称。
这些统计只能描述一次重建的差异，不能分别量化手动 range、tactic 波动和布局变化的独立贡献。

## D2：全量 MSE Range 的真实效果

全部数据使用同一正式阈值和后处理，不降低 Score 阈值补框：

| Engine | 检测框 | 匹配 ORT | Missing | Extra | 门槛 |
| --- | ---: | ---: | ---: | ---: | --- |
| ORT 参考 | 55 | — | — | — | 参考 |
| TRT FP32 | 55 | 55 | 0 | 0 | PASS |
| TRT FP16 | 55 | 55 | 0 | 0 | PASS |
| 原 Entropy | 0 | 0 | 55 | 0 | FAIL |
| MinMax | 21 | 17 | 38 | 4 | FAIL |
| D1 原 Entropy R | 0 | 0 | 55 | 0 | FAIL |
| D2 MSE-selected R | **26** | **21** | **34** | **5** | **FAIL** |

固定 575 个 ORT 前景 anchor 的分支统计（Bbox 单位为模型输入像素）：

| Engine | 平均 Score | 中心 Mean L2 | 中心 P95 L2 | 中心 Max L2 | Width MAE | Height MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ORT | 0.437868 | 0 | 0 | 0 | 0 | 0 |
| 原 Entropy | 0.007176 | 15.0416 | 34.6748 | 65.8334 | 68.5456 | 124.9741 |
| MinMax | 0.193951 | 5.7511 | 20.5051 | 63.7832 | 11.6523 | 16.4947 |
| D1 | 0.006717 | 15.0105 | 34.7153 | 65.4883 | 69.3508 | 125.1878 |
| D2 | **0.203847** | **4.8459** | **18.0310** | **52.1452** | 13.5752 | 17.3168 |

D2 相比 D1 显著缓解了 Score 塌缩与几何失真，但相比 MinMax 的改善有限且并非全面：中心误差降低，宽高 MAE 反而略大，Extra 由 4 增至 5。
不能用“26 个检测框”代替“恢复 26 个正确框”；其中只有 21 个匹配 ORT。

全部 96,600 个 anchor 相对 ORT 的原始输出误差：

| Engine | Bbox MAE | Bbox RMSE | Bbox Max Abs | Score MAE | Score RMSE | Score Max Abs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原 Entropy | 16.63663 | 24.61497 | 172.82101 | 0.013169 | 0.041968 | 0.730074 |
| MinMax | 11.39870 | 16.51680 | 172.15353 | 0.017193 | 0.034640 | 0.656915 |
| D1 | 16.66074 | 24.64529 | 172.86392 | 0.013161 | 0.041947 | 0.730093 |
| D2 | 9.84654 | 15.33973 | 172.10629 | 0.009078 | 0.030434 | 0.650766 |

D2 的匹配框最小 IoU 为 **0.595891**（要求≥0.95），最大 Score 差 **0.319459**（要求≤0.02），最大中心归一化偏移 **0.033551**（要求≤0.01），对应原图中心偏移 **21.4725 px**。同 anchor 跨过 0.3 的翻转数为 496。因此并非只因少量漏框导致 FAIL。

## 构建后的实际量化边界

| 指标 | 原 Entropy | D1 | D2 |
| --- | ---: | ---: | ---: |
| 执行层数 | 162 | 167 | 164 |
| 目标中 Confirmed INT8 | 128 | 128 | **127** |
| 目标中 Non-INT8 | 0 | 0 | **1** |
| 目标中 Unresolved | 0 | 0 | 0 |
| 纯 INT8 可见 I/O 层 | 142 | 140 | 144 |
| FP32+INT8 可见 I/O 层 | 7 | 10 | 9 |
| FP16+INT8 可见 I/O 层 | 3 | 2 | 0 |
| 纯 FP16 可见 I/O 层 | 2 | 4 | 0 |
| 纯 FP32 可见 I/O 层 | 8 | 11 | 11 |

**D2 的 `1524` 是 Non-INT8**：`Conv_3` 输出以及 `PWN(PWN(Sigmoid_4), Mul_5)` 输入均显示 `Row major linear FP32`。它的范围设置成功，但不能声称实际仍有 INT8 clipping 发生在这个边界。
其余 127 个目标保留可映射 INT8 证据。没有为了凑满 128 个 INT8 边界额外强制层精度。

D2 相比 D1 有 161 个同名执行层，88 个至少一项已比较字段变化；81 个 `TacticValue`、57 个 `TacticName` 变化，新增 3 个、删除 6 个层名。
因此，这轮证明的是“以 MSE Range 配置重建的 Engine 获得改善”，无法把改善拆成各个 scale 的纯贡献，也不能声称 128 个孤立 QDQ 优化均在完全相同的执行图上实现。

两轮仍出现 95 项 FP16 subnormal、41 项低于最小正 FP16 subnormal 的权重转换警告。D2 的 Inspector 未见 FP16 I/O、123 个卷积权重条目均报告 Int8；警告与最终执行精度是不同层面的信息，尚无证据据此认定此次残余误差由 FP16 权重转换导致。

## 验证与阶段结论

- D1/D2 均读取原 cache 2 次、写 cache 0 次、新 batch 请求 0 次；原文件哈希不变。
- 两轮均为 128 个独立 Tensor、128 次设置和读回通过、已有 range 数为 0。
- 两轮 C++ 预处理相对 frozen input 最大差 0；image / tensor 路径原始输出最大差 0；C++ / Python 后处理最大差 0。
- 42 项 Python 测试通过，含新增 Inspector 局部 Concat 防误映射和 tactic 差异检查；独立构建目录的 3 项 CTest 通过。
- 原模型、cache、历史 Engine 以及输入数据的来源哈希核验通过；Final Validation 未使用。

结论：**离线 MSE Range 的优势部分转化成了端到端改善，但没有恢复足够的检测能力。** 相对 MinMax，21/55 对 17/55 的匹配提升不足以宣称量化问题已解决。
这更接近计划中的“仍与 MinMax 接近”分支。后续应结合实际边界变化、未覆盖运算与端到端敏感性决定下一轮干预，而不是立刻把孤立 QDQ 排名当作 FP16 fallback 清单。
D3/D4 留待下一项明确实验，不在本轮继续构建。

## 结果与复现路径

实验目录：`experiments/h3_2_d_range_intervention/`。
每轮保存 `config.json`、`range-application.json`、`build.log`、`build-meta.json`、`model.engine`、`layers.json`、`tensor/`、`image/`、`complete.json`。
`input-lock.json` 固定原模型、cache、C2 选参结果、数据、构建二进制和源码。大型二进制/图片保留在被 Git 忽略的实验目录。

| 资产 | SHA-256 |
| --- | --- |
| D1 Engine | `762bdb20bd9d484ffd45bc236982cb7a48dee1839ebd84cdc47f7781cd0ccb0d` |
| D2 Engine | `2a22df8a532bcb1a2c91cb1e259c477315813a2fa79fadba1a1732d4048919df` |
| 原 Entropy Cache | `0d38c7637cb28dfdb2b053e6407ed354830f34733d41e7da338d70794d7e813f` |

命令从仓库根目录执行；已经完成的目录拒绝覆盖：

```bash
cmake -S . -B build-range -DCMAKE_BUILD_TYPE=Release -DEDGE_BUILD_YOLO=OFF -DEDGE_BUILD_VIDEO=OFF -DEDGE_BUILD_RTMDET=ON -DBUILD_TESTING=ON
cmake --build build-range --target rtmdet_range_intervention -j4
/home/ssd/anaconda3/envs/py38/bin/python tensorrt-rtmdet-hand/scripts/run_range_intervention.py prepare
/home/ssd/anaconda3/envs/py38/bin/python tensorrt-rtmdet-hand/scripts/run_range_intervention.py d1
/home/ssd/anaconda3/envs/py38/bin/python tensorrt-rtmdet-hand/scripts/run_range_intervention.py d2
/home/ssd/anaconda3/envs/py38/bin/python tensorrt-rtmdet-hand/scripts/analyze_range_intervention.py
/home/ssd/anaconda3/envs/py38/bin/python tensorrt-rtmdet-hand/scripts/render_range_intervention.py
```

`prepare` 依赖已保存的历史源码快照和现有 C2/H0/H3/MinMax 资产；不是仅下载 ONNX 就能复现的独立脚本。
构建需要 Jetson GPU 权限；后续统计和绘图使用 CPU。
