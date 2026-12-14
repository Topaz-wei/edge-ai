<!-- MinMax 校准算法对照：独立构建，保持 Entropy 历史资产与阈值。 -->
# H3 MinMax INT8 对照实验

本轮根据用户要求，将校准算法切换为 `IInt8MinMaxCalibrator`，构建新的 INT8（FP16 fallback）Engine，并用完整 46 张 development 验证。没有使用最终 258 张 validation。

## 实测结论

**MinMax 明显缓解了 Score 塌缩和 Bbox 失真，但仍未通过原数值一致性门槛。**

| 指标（46 张 development） | ORT | Entropy INT8 | MinMax INT8 |
| --- | ---: | ---: | ---: |
| 最终检测框 | 55 | 0 | 21 |
| 匹配 ORT 的框 | — | 0 | 17 |
| 缺失 / 额外 | — | 55 / 0 | 38 / 4 |
| 最大 Score | 0.76720 | 0.22459 | 0.59699 |
| 固定 575 个 ORT 前景 anchor 的平均 Score | 0.43787 | 0.00718 | 0.19395 |
| 固定前景 Bbox 中心平均误差（输入 px） | 0 | 15.04157 | 5.75110 |
| 固定前景宽 / 高 MAE（输入 px） | 0 / 0 | 68.55 / 124.97 | 11.65 / 16.49 |

MinMax 匹配率为 17/55≈30.91%；匹配框最小 IoU=0.58099（门槛≥0.95）、最大 Score 差=0.32446（≤0.02）、最大归一化中心误差=0.02806（≤0.01），且仍有 missing/extra，因此明确判定 FAIL。

两条路径的输入、raw 输出及 C++/Python 后处理最大差均为 0。预处理或解码路径不一致仍不是本轮退化证据。

### Range 的变化

| Tensor | Entropy R | MinMax R |
| --- | ---: | ---: |
| input | 2.638073 | 2.448279 |
| 702 | 1.695249 | 7.566494 |
| 706 | 3.135202 | 18.156955 |
| 710 | 3.436775 | 22.639340 |
| 714 | 11.724761 | 76.769448 |
| 718 | 5.640020 | 25.606357 |
| 744 | 4.035673 | 15.390621 |
| 748 | 2.358707 | 8.176298 |
| 752 | 8.641597 | 38.760469 |

702/706/710/714/752 的范围大幅扩大，与前轮 ORT activation AbsMax 数值非常接近。相应可见边界仍为 INT8，详见 `comparison.json` 中的 Inspector 对照。该结果支持“范围选择是重要实验变量”，但不能证明只修正这些边界即可恢复整个网络。

### 为什么不能说问题已经解决

MinMax 把固定前景 Score 提高了，但没有回到 ORT 水平。另一方面，全部 anchor 中 Score>0.05 的数量从 ORT 的 3273、Entropy 的 1324 变为 MinMax 的 10159，说明它并非简单地把所有分数恢复到参考分布，仍有较多低分候选。

因此全量 Score MAE 反而从 0.01317 升至 0.01719，而 RMSE 从 0.04197 降至 0.03464；平均误差与较大误差的变化方向不同，需要同时观察前景、背景和检测结果。

上一轮离线研究中，AbsMax 并非 calibration MSE 最佳候选。MinMax 扩大范围可以减少参考值截断，却也增大量化步长；网络还包含权重量化、误差传播及融合变化。本轮尚不能把剩余误差确定归因于某个算子或单一原因。

### 实际层精度与验证

Inspector 共 163 层：143 层可见 I/O 为 INT8，9 层为 FP32+INT8，11 层为 FP32；没有可见 FP16 I/O。配置确实允许 FP16 fallback，但不能把它描述成“本轮实际用了 FP16 层”。历史 Entropy 为 162 层，精度分布不同，因此这不是保持融合/tactic 不变的局部 range 干预。

仍有 95 个权重的 FP16 subnormal、41 个低于最小 FP16 subnormal 转换警告；这些构建警告不等价于实际运行层使用 FP16，也不单独证明根因。

C++ 构建通过，285 张 fresh calibration 通过；错误算法配置被拒绝；34 项 CPU 测试通过；历史 H0/H1/H2/H3 来源身份核验通过。没有性能基准测试，也没有人工视觉验收。本轮输出供用户评审，不自动替换候选部署版本。

## 控制变量

| 项目 | 设置 |
| --- | --- |
| 模型 | 冻结的 RTMDet-Hand pre-NMS ONNX |
| 构建器 | 公共 C++ `edge::trt::buildEngine` |
| 校准数据 | 285 个冻结整图 FP32 张量，原顺序 |
| 校准 / 推理输入 | `[1,3,320,320]`，FP32 |
| Workspace | 2 GiB |
| INT8 / FP16 fallback / TF32 | ON / ON / OFF |
| 算法 | MinMax；历史对照为 EntropyCalibrator2 |
| Cache | 新生成，禁止复用，确认实际消费 285 个样本 |
| 验证 | 46 development，冻结 tensor / 原图+C++预处理两条路径 |
| 后处理与门槛 | 沿用 H3：业务 score > 0.3，不放宽验收阈值 |

新 [MinMax 适配器](../include/minmax_calibrator.hpp) 继承 TensorRT 的 `IInt8MinMaxCalibrator`，复用原数据供给器的 `getBatch`、文件哈希检查和 cache 回调。算法由适配器继承的 `getAlgorithm()` 返回 `kMINMAX_CALIBRATION`；并不是只改配置文件里的名称。

[独立 C++ 入口](../apps/build_minmax.cpp) 将这个适配器交给公共 Builder。原 Entropy 入口、源文件和可执行文件保持独立，以免破坏历史实验的来源锁。

## 复现与产物

```bash
cmake -S . -B build-shared
cmake --build build-shared --target rtmdet_minmax -j4
/home/ssd/anaconda3/envs/py38/bin/python tensorrt-rtmdet-hand/scripts/run_minmax.py prepare
/home/ssd/anaconda3/envs/py38/bin/python tensorrt-rtmdet-hand/scripts/run_minmax.py build
/home/ssd/anaconda3/envs/py38/bin/python tensorrt-rtmdet-hand/scripts/validate_minmax.py
/home/ssd/anaconda3/envs/py38/bin/python tensorrt-rtmdet-hand/scripts/compare_minmax.py
```

`prepare/build` 拒绝覆盖已有结果。构建与推理需要 GPU 访问权限。

- Engine：`engines/rtmdet_hand_int8_minmax_fp16.engine`
- Cache、metadata、日志、两条路径原始输出：`validation/h3-minmax/`
- [46 图可视化](../validation/h3-minmax/review/index.html)
- [范围与 Score 分布图](../validation/h3-minmax/review/comparison.png)
- 汇总：`benchmarks/h3-minmax.json`
- Entropy/MinMax 分支与范围对照：`validation/h3-minmax/comparison.json`

## 解释限制

这是改变校准算法后的完整 TensorRT 构建，算法变化还可能影响精度选择、融合和 tactic。它不是仅修改某五个 Tensor 范围的受控局部干预，也不能证明某一个早期层是唯一根因。

MinMax 的 cache 范围来自 TensorRT 校准执行，不要求与此前 ORT activation 的离线 AbsMax 逐元素相同。cache 中有某个 Tensor 的范围，不代表该位置一定以 INT8 执行；需结合本轮 Inspector。

检测匹配是相对于 ORT FP32 的 deployment consistency，不是真实 GT recall、precision 或 mAP。即使明显改善，也保留原验收门槛和失败项。
