<!-- 本文记录 D2 基础上的模块级 Selective FP16 对照、精度约束和开发集结果。 -->
# H3：模块级 Selective FP16

本轮研究在 D2 的 MSE-selected range 基础上，恢复完整计算模块的高精度计算能挽回多少检测一致性。
这是主动精度干预，与 H3.1-B 提取模块出口的观测实验不同。

## 开发集结果

**完整 Backbone 回退恢复全部55个参考框，仍多出3框，四组混合精度均未通过。** 优先研究 Backbone 与下游组合。仅恢复前13个卷积所在的计算块就能挽回28个匹配，但额外框从5增到13。

| 组别 | 匹配 / 55 | 缺失 | 额外 | 最小 IoU | 最大分差 | 最大中心归一化偏移 | 前景分数 MAE | 前景中心平均误差（输入像素） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 历史 D2 | 21 | 34 | 5 | .596 | .3195 | .03355 | .23620 | 4.846 |
| D2 重建 | 22 | 33 | 5 | .635 | .2865 | .02112 | .22777 | 4.379 |
| Stem＋Stage1 | 50 | 5 | 13 | .661 | .1527 | .01947 | .06953 | 1.988 |
| Backbone | 55 | 0 | 3 | .816 | .1159 | .01068 | .05051 | 1.214 |
| Neck | 25 | 30 | 6 | .641 | .2460 | .02147 | .21288 | 4.018 |
| Head | 23 | 32 | 5 | .628 | .2913 | .02155 | .21860 | 4.273 |
| FP16 控制 | 55 | 0 | 0 | .993 | .0036 | .00020 | .00069 | .033 |

Backbone 组最小 IoU 出现在 DEV0007。补充交换该组与 ORT 的同 anchor 输出，沿用冻结后处理。用 ORT 框配该组分数仍匹配55个，且同样在 DEV0008、DEV0024、DEV0044 各多1框。用该组框配 ORT 分数匹配55个，在 DEV0007 多1框。前一种组合说明分数变化足以复现这三张图的额外框计数，后一种说明几何变化也能影响 NMS。交换结果仅用于诊断，无法据此定位分类卷积。

建议下一轮固定 Backbone 高精度，分别追加 Neck 和 Head 回退，比较仅剩 Head 或 Neck 可量化时的损失。先查 DEV0007 和三张额外框图，同时保留46图门槛。单独回退 Neck 或 Head 收益有限，不能据此断定它们在高质量输入下可安全量化。

[完整指标](../benchmarks/h3-selective-fp16.json) · [46 图对照](../experiments/h3_selective_fp16/review/index.html) · [边界核验](../experiments/h3_selective_fp16/boundary-audit.json)

## 执行核验

2026-12-14 构建，代码基线 `2f32f739cfc188db8c09dffe66ed9f3dd32fb357`，TensorRT 8.5.2，CUDA 11.4。实验目录中保留 working-tree.patch、source_executed 和 execution-environment.json。初次沙箱 CUDA 801 失败日志单独保存，随后使用 Jetson GPU 完成六组。

六组预处理、双路径输出、C++ 与 Python 后处理最大差均为0。五组 INT8 各读取 cache 两次，FP16 控制组未读取。各组均无写入或新 batch。两组空约束对照的 OBEY 标志也开启，实际指定层数为0。历史 D2 与本轮重建的 Bbox、Score 最大绝对差为117.211输入像素、0.4608。每组只构建一次，融合和 tactic 会改变，无法可靠区分小幅收益与构建波动。

四组受保护卷积均可映射，权重均显示 Half，可见 I/O 均无 INT8。其余卷积权重分别有110、70、89、87项显示 Int8。Stem＋Stage1 的752和 Backbone 的923仍有 INT8 表示。Neck 和 Head 入口均可见 INT8 证据，反量化无法恢复已损失的信息。边界统计含同形 Reformat 别名，不能据此认定受保护卷积自身使用了 INT8。

## 实验定义

| 名称 | 干预 | 受保护卷积数 | 模块边界 |
| --- | --- | ---: | --- |
| `d2_repeat` | 沿用 D2 范围重建，不加精度约束 | 0 | 原始输出 |
| `stem_stage1` | Stem＋Stage1 FP16 | 13 | input → 752 |
| `backbone` | 完整 Backbone FP16 | 53 | input → 811 / 870 / 923 |
| `neck` | 完整 Neck FP16 | 34 | 811 / 870 / 923 → 1001 / 1039 / 1077 |
| `head` | 三尺度共享卷积、分类和回归 FP16；末端解码 FP32 | 36 | 1001 / 1039 / 1077 → 1415 / 1442 |
| `fp16_control` | 同实验工具取消 INT8，不施加层约束 | 0 | 全网 FP16-enabled，允许 FP32 |

模块由 ONNX 依赖图的祖先集合确定，不按浮点 Tensor 的误差排名挑选，不把多尺度分支当作串行模块。
本轮 Head 包含 `Conv_289` 开始的三尺度共享卷积，范围比 C2 统计表中按 landmark 划分的 Head 更完整。

共同使用原 pre-NMS ONNX、FP32 输入 `[1,3,320,320]`、原 Bbox/Score 两个输出、2 GiB workspace、TF32 OFF。
前五组沿用 D2 的128个范围、原 Entropy cache，仅允许读取 cache，不能请求新校准 batch 或写 cache。
FP16 控制组不施加 range、不使用 calibrator。未增加中间输出，未使用258张 Final Validation，未替换部署候选。

选中计算节点设置 `setPrecision` 与 `setOutputType`，启用 `OBEY_PRECISION_CONSTRAINTS`，保存设置读回证据。
Transpose / Reshape / Unsqueeze / Gather 不施加计算精度约束；这些布局与索引节点由上下游计算边界约束，并结合 Inspector 解释。
对外输出仍为 FP32。Head 组同时改变卷积与解码，不能拆分两者的贡献。

Neck / Head 的前驱不回退，其入口可能已经带有 INT8 误差。因此单独回退无明显收益不能排除该模块在高质量输入下的量化敏感性。
退出受保护模块后，未保护的下游仍可能重新量化；本轮不是替换中间激活的 oracle。

## 来源和验证

实验目录：`experiments/h3_selective_fp16/`。

- 修改公共 Builder 前，完整核验 D1/D2 来源、双路径原始结果和历史基线，并保存旧 Builder 源码快照。
- 公共 Builder 只增加默认关闭的通用精度约束开关；模型分组和 range 策略留在 RTMDet。
- 每组保留 config、范围/约束应用审计、build log、Engine、Inspector、双路径输出和完成标记。
- 同一46张开发图分别通过 frozen tensor 与 raw image 两条 C++ 路径；核验预处理、原始输出和 C++/Python 后处理。
- 继续采用 Missing=0、Extra=0、最小 IoU≥0.95、最大 Score 差≤0.02、最大归一化中心偏移≤0.01。
- 固定575个 ORT 前景 anchor，记录分数、中心、宽高误差，并按 stride 8/16/32 分组。
- Inspector 核验受保护卷积映射及权重类型；可见 I/O 不等于所有内部算术精度。

这些指标表示相对 ORT 的部署一致性，不是人工 GT AP/Recall。未执行性能测试。

## 复现入口

```bash
cmake -S . -B build-selective -DCMAKE_BUILD_TYPE=Release -DEDGE_BUILD_YOLO=OFF -DEDGE_BUILD_VIDEO=OFF -DEDGE_BUILD_RTMDET=ON -DBUILD_TESTING=ON
cmake --build build-selective -j4
/home/ssd/anaconda3/envs/py38/bin/python tensorrt-rtmdet-hand/scripts/run_selective_fp16.py prepare
/home/ssd/anaconda3/envs/py38/bin/python tensorrt-rtmdet-hand/scripts/run_selective_fp16.py all
/home/ssd/anaconda3/envs/py38/bin/python tensorrt-rtmdet-hand/scripts/analyze_selective_fp16.py
/home/ssd/anaconda3/envs/py38/bin/python tensorrt-rtmdet-hand/scripts/audit_selective_boundaries.py
```

依赖已有 D2、H0/H2 基线和构建前源码快照；不是仅有 ONNX 即可运行的独立示例。已准备或运行的目录拒绝覆盖。
`all` 用于全新实验；部分完成后按单个 mode 继续。失败重试需先明确归档原尝试，不覆盖日志。

## E1、E2 组合回退（2026-12-15）

两组均恢复全部55个参考框，各多4框，均未通过原门槛。相对只保护 Backbone，两组平均误差均有改善，最差样本仍偏离明显。

| 方案 | Half / Int8 卷积权重条目 | 匹配 / 额外 | 前景分数 MAE | 前景中心均值（输入 px） | 最小 IoU | 最大分差 | 最大归一化中心偏移 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Backbone | 53 / 70 | 55 / 3 | .05051 | 1.214 | .8161 | .1159 | .01068 |
| E1 保护 Backbone＋Neck | 87 / 36 | 55 / 4 | .02653 | .782 | .7775 | .0630 | .02157 |
| E2 保护 Backbone＋Head | 89 / 34 | 55 / 4 | .03887 | .864 | .8414 | .0892 | .01071 |

E1 的 Head 36 个卷积、E2 的 Neck 34 个卷积全部匹配到 Int8 权重条目。保护卷积可见 I/O 均无 INT8。Head 保护延续上轮 FP32 解码设置。两组各构建一次，结果包含交界处转换及 tactic 变化，不能拆成各层独立误差。

E1 最小 IoU 出现在 DEV0005，E2 在 DEV0018。共同多框图为 DEV0008、DEV0024、DEV0044，另有 E1 的 DEV0033 和 E2 的 DEV0019。使用原组分数配 ORT 框，逐图多框数量保持一致。用 ORT 分数配原组框，两组均无漏框和多框。这里仅比较匹配计数，未证明几何和分数满足全部门槛。分数变化足以复现额外框，E2 在 Head 已保护时仍出现该现象，说明上游量化也会影响分数。

建议优先拆 E1 的分类和回归路径，保持三尺度共享卷积的精度策略一致，比较额外框与最差 IoU。E2 可按 Neck 上采样、下采样融合路径细分。两组均未替代部署基线。

[逐图匹配、输出交换和构建哈希](../benchmarks/h3-combined-fp16.json)保留在仓库，原始结果位于 experiments/h3_combined_fp16/。复用上一轮冻结的程序和来源锁，合并已有层约束。46图双路径输入和原始输出一致，C++ 与 Python 解码差小于 1e-6。未使用最终验证集，未测性能。

从仓库根目录运行，prepare 仅用于新目录。

```bash
/home/ssd/anaconda3/envs/py38/bin/python tensorrt-rtmdet-hand/scripts/run_combined_fp16.py prepare
/home/ssd/anaconda3/envs/py38/bin/python tensorrt-rtmdet-hand/scripts/run_combined_fp16.py all
/home/ssd/anaconda3/envs/py38/bin/python tensorrt-rtmdet-hand/scripts/analyze_combined_fp16.py
```

## F1～F3 出口两侧局部回退（2026-12-15）

局部回退提高了匹配数，但三组均未通过。F3 的两个目标出口均保持 FP16，仍缺12框、多16框。仅保护两处无法复现整个 Stem＋Stage1 回退的收益。

| 组别 | Half / Int8 卷积权重 | 匹配 | 缺失 | 额外 | 前景分数 MAE | 中心均值（输入 px） | 最小 IoU | 最大分差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D2 重建 | 0 / 123 | 22 | 33 | 5 | .22777 | 4.379 | .635 | .2865 |
| F1 保护 710 | 3 / 120 | 36 | 19 | 23 | .14791 | 3.123 | .640 | .3385 |
| F2 保护 752 | 3 / 120 | 30 | 25 | 6 | .17336 | 2.807 | .695 | .2358 |
| F3 联合保护 | 5 / 118 | 43 | 12 | 16 | .12875 | 2.805 | .574 | .1945 |
| Stem＋Stage1 | 13 / 110 | 50 | 5 | 13 | .06953 | 1.988 | .661 | .1527 |

F1 指定 Conv_6 和 Conv_9 及各自 SiLU，F2 指定 Conv_39 和 Conv_42 及各自 SiLU，F3 合并两组。沿 710→Conv_9、752→Conv_42 追踪目标路径，均经一次 Reformat 从通道优先的 FP16 格式转换到线性 FP16，未见 INT8 中转。除指定卷积外，F1、F3 的 Conv_3 和 F2 的 Conv_36 也报告 Half 权重。每组一次构建，无法拆分自动回退、融合、tactic 与目标边界的独立影响。上轮整段回退未保护 Conv_42，两者并非严格嵌套。

固定后处理交换输出，表中为缺失 / 额外。组合仅用于诊断。

| 输出组合 | F1 | F2 | F3 |
| --- | ---: | ---: | ---: |
| ORT 框＋实验分数 | 19 / 30 | 25 / 7 | 11 / 22 |
| 实验框＋ORT 分数 | 2 / 14 | 1 / 26 | 0 / 16 |

F3 用参考分数能消除漏框，保留实验框仍会产生额外检测。仅校正分数不足以通过。此前 ONNX 双点撤销得到53匹配，真实 F3 只有43，模拟与真实边界和权重策略有差异。下一轮建议以完整 Stem＋Stage1 为起点，追加保护 Conv_42＋SiLU 后固定两端，分别恢复中间 CSP 分支和注意力块的 INT8，观察是否能缩减保护范围。若优先追求门槛，应从已通过的 FP16 控制组逐块加入 INT8。

[完整指标和路径](../benchmarks/h3-local-fp16.json)保留逐图结果、构建哈希和交界格式。沿用上轮程序、D2 的128个范围及来源锁，46图双路径输入和原始输出一致，C++ 与 Python 解码最大差小于 1e-6。未使用最终验证集，未测性能。原始产物见 experiments/h3_local_fp16/。从仓库根目录运行，已完成目录只需执行分析。

```bash
/home/ssd/anaconda3/envs/py38/bin/python tensorrt-rtmdet-hand/scripts/run_local_fp16.py prepare
/home/ssd/anaconda3/envs/py38/bin/python tensorrt-rtmdet-hand/scripts/run_local_fp16.py all
/home/ssd/anaconda3/envs/py38/bin/python tensorrt-rtmdet-hand/scripts/analyze_local_fp16.py
```

## G0～G3 从浮点基线逐段启用 INT8（2026-12-15）

G0 通过，G1～G3 均未通过。G1 在46张开发图中无漏框或额外框，仍有11张图的几何或分数超差。相对于 ORT 的55个参考检测，结果如下。

| 组别 | INT8 权重条目 | 匹配 / 额外 | 最小 IoU | 最大分差 | 最大归一化中心偏移 | 前景分数 MAE | 前景中心均值（输入 px） | 失败图数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G0 全部计算层指定浮点 | 0 | 55 / 0 | .9930 | .00221 | .00032 | .00066 | .033 | 0 |
| G1 Stage3 | 14 | 55 / 0 | .8245 | .05725 | .00462 | .01243 | .288 | 11 |
| G2 Stage4 | 12 | 55 / 1 | .8789 | .05139 | .00571 | .01258 | .270 | 10 |
| G3 Stage3＋Stage4 | 26 | 55 / 1 | .8288 | .06000 | .00574 | .01708 | .408 | 20 |

G2、G3 的额外框均来自 DEV0024。三组最大中心偏移均达标，最小 IoU 和最大分差均未达标。继续使用冻结 NMS，通过原始分数和四坐标唯一反查每个匹配框的 anchor。对低 IoU 框另取 Engine 在 ORT 所选索引上的框，比较同索引 IoU。

| 组别 | IoU 低于 .95 的匹配框 | 其中所选 anchor 改变 | 其中固定索引后达标 |
| --- | ---: | ---: | ---: |
| G1 | 6 | 4 | 4 |
| G2 | 9 | 3 | 2 |
| G3 | 15 | 7 | 3 |

G1 的最低同索引 IoU 为 .9311，G2 为 .9065，G3 为 .9093。候选选择变化可解释部分几何偏差，同索引回归仍有损失。固定索引仅用于诊断，不更改验收结果。下一轮优先把 G1 拆成下采样、CSP 主体、注意力和出口投影，比较前景分差、同索引 IoU 和最终候选切换。尚未测性能，少量卷积量化的收益待验证。

四组使用同一 D2 范围、原 cache、INT8 和 FP16 开关。G0 复用上轮所有模块的浮点约束，包含 FP32 解码。其余组分别释放 811→870、870→923 或两段的计算层约束。Inspector 确认目标卷积全部报告 Int8 权重，余下卷积均报告 Half。每组构建一次，布局与 tactic 差异仍可能影响结果。46图双路径输入、原始输出一致，解码误差小于 1e-6。未使用最终验证集。

[完整结果和候选索引](../benchmarks/h3-stage-int8.json)包含逐图失败原因与目标执行层。原始数据位于 experiments/h3_stage_int8/。使用上一轮冻结的 Builder 和来源锁，从仓库根目录执行，已有目录只需运行分析。

```bash
/home/ssd/anaconda3/envs/py38/bin/python tensorrt-rtmdet-hand/scripts/run_stage_int8.py prepare
/home/ssd/anaconda3/envs/py38/bin/python tensorrt-rtmdet-hand/scripts/run_stage_int8.py all
/home/ssd/anaconda3/envs/py38/bin/python tensorrt-rtmdet-hand/scripts/analyze_stage_int8.py
```
