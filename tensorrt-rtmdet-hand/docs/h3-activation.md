<!-- H3.1-B中间Activation实验，正式资产保持冻结，观测结果来自独立诊断engine。 -->
# H3.1-B：中间Activation定位

本实验沿用[设计与节点表](../../docs/superpowers/specs/2026-11-17-rtmdet-activation-diagnosis.md)，导出13个中间输出和2个最终输出。使用46张冻结开发图；校准使用原285个张量和固定顺序，未使用258张validation。

## 实验实现

- [图准备](../scripts/prepare_activation_probe.py)：检查模型身份、shape及共享入口消费者，独立导出`validation/h3-activation/probe.onnx`。原始ONNX不变。
- [C++诊断入口](../apps/activation_probe.cpp)：通过公共Builder构建FP32/FP16/INT8；统一2 GiB workspace、TF32 OFF、静态batch1、FP32具名I/O。INT8启用FP16 fallback，复用RTMDet EntropyCalibrator2，强制消费285个张量并保存独立cache。
- [采集与完成记录](../scripts/capture_activation_probe.py)：ORT和TRT先覆盖8个代表样本，TRT再执行46图；按名字和shape保存FP32原始二进制。阶段完成标记绑定文件哈希，仅跳过已验证完成的阶段。
- [统计](../scripts/activation_metrics.py)：FP64统计MAE、RMSE、Max Abs、Relative L2、Cosine、min/max/mean/std。零范数明确未定义；非有限不隐式剔除。
- [分析与图表](../scripts/analyze_activation_probe.py)：逐图统计并汇总分位数；独立比较诊断engine最终输出与同精度原engine，保留观测扰动。

输出目录`validation/h3-activation/`不提交Git；报告摘要可提交。`implementation-provenance.json`及完成记录保存执行来源、环境版本和哈希。构建中断保留日志，重试日志拒绝覆盖。

## 复现入口

已有目录不要重复prepare。首次准备与编译：

```bash
/home/ssd/anaconda3/envs/py38/bin/python tensorrt-rtmdet-hand/scripts/prepare_activation_probe.py
cmake -S . -B build-shared
cmake --build build-shared --target rtmdet_probe -j4
```

采集（GPU阶段分别执行，避免单次任务时间过长）：

```bash
/home/ssd/anaconda3/envs/py38/bin/python tensorrt-rtmdet-hand/scripts/capture_activation_probe.py ort
/home/ssd/anaconda3/envs/py38/bin/python tensorrt-rtmdet-hand/scripts/capture_activation_probe.py fp32
/home/ssd/anaconda3/envs/py38/bin/python tensorrt-rtmdet-hand/scripts/capture_activation_probe.py fp16
/home/ssd/anaconda3/envs/py38/bin/python tensorrt-rtmdet-hand/scripts/capture_activation_probe.py int8
/home/ssd/anaconda3/envs/py38/bin/python tensorrt-rtmdet-hand/scripts/analyze_activation_probe.py
```

若某阶段中断，保留失败目录与日志后在独立路径重做；不能只创建完成标记。若仅日志存在而engine不存在，可先归档日志再重试该阶段。

## 解释边界

暴露中间输出可能改变融合、重格式化和精度选择。Inspector仅显示可见I/O格式，不能代表所有内部算术。P3/P4/P5是并行多尺度，不应当作三个顺序模块。

本实验只能定位“所选观测点首次明显偏离的区间”，不能仅凭末端Cosine或一次诊断engine宣称原始engine某个算子是根因。正式阈值保持0.3；MinMax及选择性FP16实验尚未开展。

## 结果（2026-11-17）

四精度均已完成46图采集，13个中间观测点及2个最终输出全部有限；中间统计包含46×15组对照。全部TRT精度均先完成8图pilot再完成46图full，使用同一组输入。

**本轮最早可观测的明显偏离已出现在Backbone Stage 1末端752，而非仅在Head。** 因为没有观测752之前的节点，范围只能收窄到输入→Stem→Stage 1区间，尚不能指认具体算子，也不能证明原始engine完全相同的内部路径。

### 中间特征

下表为相对ORT的逐图指标中位数，不是把所有图拼接后的全局指标。

| 位置 / Tensor | FP32 Relative L2 | FP16 Relative L2 | INT8 Relative L2 | INT8 Cosine |
| --- | ---: | ---: | ---: | ---: |
| backbone_stage1 / 752 | 1.41753e-05 | 0.00535902 | 0.608046 | 0.808517 |
| backbone_stage2 / 811 | 1.1171e-05 | 0.00280927 | 0.505631 | 0.863318 |
| backbone_stage3 / 870 | 1.12047e-05 | 0.00300346 | 0.664424 | 0.762198 |
| backbone_stage4 / 923 | 1.02079e-05 | 0.00337148 | 1.006654 | 0.442479 |
| shared_head_s8 / 1085 | 9.26478e-06 | 0.0024005 | 0.498261 | 0.876033 |
| shared_head_s16 / 1093 | 6.20867e-06 | 0.00201331 | 0.580862 | 0.831650 |
| shared_head_s32 / 1101 | 5.01566e-06 | 0.00173418 | 0.730863 | 0.709832 |
| cls_logits_s8 / 1118 | 6.62221e-06 | 0.00129207 | 0.332742 | 0.950144 |
| cls_logits_s16 / 1154 | 1.3832e-05 | 0.00407573 | 0.567905 | 0.825769 |
| cls_logits_s32 / 1190 | 4.50635e-06 | 0.00122218 | 0.355204 | 0.942570 |
| reg_raw_s8 / 1135 | 7.48445e-06 | 0.00239164 | 0.628131 | 0.910422 |
| reg_raw_s16 / 1171 | 3.10641e-06 | 0.00111906 | 0.476300 | 0.894575 |
| reg_raw_s32 / 1207 | 2.01044e-06 | 0.000767633 | 0.387125 | 0.927017 |

752在所有46图上的INT8 Relative L2为0.579～0.616，并非单张离群图；INT8对TRT FP32的比较也得到几乎相同结果。FP16在所有13个观测点、46图上的Cosine最低约0.999978。

Stage 4的Cosine下降最明显，但不能因此把Stage 4视为首个错误来源，因为Stage 1已经严重偏离。分类logits部分尺度的Cosine仍较高，不代表前景检测正常：全图logits相似性可能被大量背景位置主导，仍需结合H3.1-A的固定前景anchor结果。

### 观测扰动必须保留

| 诊断精度 | 相对同精度原engine Bbox Max Abs（输入px） | Score Max Abs | 诊断框数 | 相对ORT缺失 / 额外 |
| --- | ---: | ---: | ---: | --- |
| ort | 0 | 0 | 55 | 0 / 0 |
| fp32 | 0.00031280518 | 2.1457672e-06 | 55 | 0 / 0 |
| fp16 | 4.46875 | 0.015173852 | 55 | 0 / 0 |
| int8 | 42.681519 | 0.25994313 | 5 | 55 / 5 |

以上Bbox误差覆盖全部候选，不仅是最终保留框；缺失/额外基于IoU≥0.5匹配ORT的55个框，不是真实GT精度。

**原始INT8是0框，诊断INT8为5框，且5框均未匹配到ORT参考框。** 两者都严重失败，但并非数值等价。诊断中间Activation只能作为定位线索，不能作为原engine逐层执行事实。这也说明后续应减少同时暴露的观测点，避免直接据此选择fallback层。

### 校准与Inspector

诊断INT8重新消费285张校准张量，未复用cache；新cache SHA256为`0d38c7637cb28dfdb2b053e6407ed354830f34733d41e7da338d70794d7e813f`，与原H3字节相同。这里仅说明这两次校准的cache结果相同，不说明engine融合、tactic和最终数值相同。

Inspector可见I/O格式统计：

- fp32：262层，{'FP32': 262}。
- fp16：264层，{'FP16+FP32': 26, 'FP16': 224, 'FP32': 14}。
- int8：183层，{'FP32+INT8': 26, 'INT8': 141, 'FP32': 16}。

诊断INT8虽允许FP16 fallback，但Inspector没有可见FP16 I/O格式；不能据开关名称写成实际存在FP16层，也不能仅凭I/O格式断言所有内部算术精度。

### 下一步建议与当前边界

本轮完成粗粒度定位，不进行MinMax或Selective FP16。建议下一轮把观测范围缩至Stem/Stage 1，优先采用少量或单点输出，并继续检查末端扰动；先区分第一层卷积、激活、下采样与Stage 1块之间的误差来源。当前证据不足以决定改校准算法还是指定某层FP16。

### 产物与验证

- [四精度曲线及指标页面](../validation/h3-activation/review/index.html)。
- [完整统计JSON](../benchmarks/h3-activation.json)：逐图MAE/RMSE/Max Abs/Relative L2/Cosine、双方min/max/mean/std、同精度原engine末端扰动、Inspector摘要及来源哈希。
- 原始二进制位于`validation/h3-activation/{ort,fp32-full,fp16-full,int8-full}/`，命名`<DEV_ID>_<输出别名>.bin`，FP32 shape见`full.json`。
- FP16首次构建以143退出，未产生engine；日志保留为`fp16-build.interrupted-attempt1.log`。分阶段重试完成，不覆盖旧日志。
- 完成记录保存精确执行脚本身份；日志保护修正前使用的脚本归档为`capture_activation_probe.executed-v1.py`，迁移说明见`provenance-migration.json`。
- 21项Python测试、C++参考测试通过；原有H0/H1/H2/H3锁定资产复核通过。
