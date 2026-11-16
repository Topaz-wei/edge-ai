<!-- 本文记录RTMDet INT8 PTQ的校准策略、构建身份及开发集验证口径。 -->
# H3：RTMDet-Hand INT8 PTQ

本轮使用H0冻结的BGR整图输入和预NMS派生图，模型专用C++校准器复用公共Builder。
H1/H2原始engine、C++离线程序、reference及数值门槛不改变。
由于H2 FP16已通过开发一致性门槛，首轮允许FP16 fallback；没有手动指定敏感层精度。

| 配置 | 本轮设置 |
| --- | --- |
| 算法 | IInt8EntropyCalibrator2 |
| 校准输入 | 285个FP32 NCHW `[1,3,320,320]` 原始二进制 |
| 校准顺序 | tensor_manifest.json顺序，与calibration image_order.txt逐项对应 |
| batch / inference profile | 固定1；MIN=OPT=MAX=`[1,3,320,320]` |
| calibration profile | 独立指定，同样为固定batch1 |
| INT8 / FP16 fallback / TF32 | ON / ON / OFF |
| workspace | 2 GiB |
| I/O | FP32，预NMS框1442与分数1415；C++ NMS |
| cache | 首轮强制全量重新校准，不读取历史cache |

[构建配置](../configs/rtmdet_hand_int8.json)在结果产生前保存。
原图零检测不剔除，校准器不重新resize、交换通道或归一化。
Python核对三组原图ID/哈希隔离、清单顺序、张量源图身份、byte count和finite；
C++再次校验285个输入、重复项、路径、SHA-256及finite，每次供给时还会复核。
异常跨noexcept回调保留并在构建结束后抛出；只有消费完整285项且cache非空才保存cache。
engine先写building文件，通过校准完成检查后再发布正式文件名。

## 文件与复现

- `scripts/audit_int8.py`：CPU资产审计。
- `src/calibrator.cpp`：真实C++校准器。
- `apps/build_int8.cpp`：独立C++构建入口，调用公共Builder。
- `scripts/run_int8.py`：编排构建和双输入路径，不使用Python TensorRT Builder。
- `scripts/validate_int8.py`：同输入ORT/FP32/FP16对照、Inspector统计和46图可视化。

```bash
cmake -S . -B build-shared -DEDGE_BUILD_RTMDET=ON -DEDGE_TRT_BUILD_BUILDER=ON
cmake --build build-shared -j4 --target rtmdet_int8
/home/ssd/anaconda3/envs/py38/bin/python tensorrt-rtmdet-hand/scripts/run_int8.py prepare
/home/ssd/anaconda3/envs/py38/bin/python tensorrt-rtmdet-hand/scripts/run_int8.py build
/home/ssd/anaconda3/envs/py38/bin/python tensorrt-rtmdet-hand/scripts/validate_int8.py
```

prepare锁定源码、二进制、配置、输入及模型身份；既有实验目录拒绝覆盖。
build必须有CUDA设备访问权限。重复新实验需显式选择新输出路径；不覆盖历史cache/engine。
本轮cache和完整元数据、日志保存在 `validation/h3-int8/`，
engine及Inspector保存在 `engines/rtmdet_hand_int8_fp16.engine*`。
cache.meta.json引用audit和配置哈希，audit记录全部校准样本路径/顺序/哈希；
input-lock进一步包含reference、实现、原始/派生模型、C++可执行文件身份。
cache元数据保存CUDA runtime与TensorRT版本以及实际消费数量，不将其它模型cache混用。

## 验收口径

46张development分别走冻结张量和C++原图路径，核对输入、raw输出和Python/C++后处理。
INT8与ORT、TRT FP32、TRT FP16分别比较；默认gate以ORT为准：
missing=extra=0、最小IoU>=0.95、最大score差<=0.02、中心偏移<=原图最长边1%。
这些是本轮预先确定的开发一致性门槛，raw MAE/RMSE/Max Abs只诊断。
匹配采用IoU>=0.5最大匹配数优先的一对一匹配，保留所有missing/extra和NMS前阈值翻转。

Inspector分类按可见层输入/输出格式，混合类别不能解读为所有内部运算都采用某种精度。
本轮不执行最终258张validation、真实性能benchmark或真实GT AP/Recall。
自动门槛、用户人工视觉认可和最终部署验收分别记录；未通过时保留结果，不自动放宽门槛。

## 首轮实测结果（2026-11-16）

**校准、构建与双路径验证流程完成；INT8（FP16 fallback）开发精度门槛未通过。**
C++校准器实际消费285项，cache_reused=0。TensorRT 8.5.2、CUDA runtime 11.4。

| 相对ORT FP32 | 结果 |
| --- | ---: |
| 开发图 | 46 |
| ORT业务框 | 55 |
| INT8业务框（score>0.3） | 0 |
| missing / extra | 55 / 0 |
| 匹配率 | 0% |
| NMS前anchor跨0.3次数 | 575 |
| INT8全开发集最高原始score | 0.2245867252 |
| Python/C++输入最大差 | 0 |
| tensor/image路径raw输出最大差 | 0 |
| Python/C++后处理最大差 | 0 |

没有匹配框，因此IoU/中心/分数匹配误差记录null，不能把空集合错误当作坐标误差0或通过。
score在业务筛选前已整体低于0.3；本次不是NMS后漏报统计或后处理语言差异。
两条路径一致只证明实现一致，不能证明量化精度足够。INT8具体退化根因尚未定位，
不降低阈值，不修改已冻结reference，不启动额外mixed precision搜索或最终validation。

实际Inspector共162层：142层仅见INT8 I/O、7层FP32+INT8、3层FP16+INT8、
2层FP16、8层FP32。确认存在真正INT8执行，允许FP16 fallback并未避免本轮退化。
日志保留95项subnormal、41项低于最小subnormal的权重转换提示，不能直接认定其为根因。

原始预测对照：[四精度46图评审页](../validation/h3-int8/review/index.html)。
逐图missing/extra、三组raw误差、构建警告和层格式详见[机器可读报告](../benchmarks/h3-int8.json)。

12项Python测试、14项CTest通过。审查修复了Inspector Int8大小写漏计，
并在最终验证中将cache metadata的engine/cache/audit/config/ONNX身份与当前文件和complete交叉核对。
全漏检统计与非有限值路径均有回归测试；184张评审图片和HTML引用已检查。

产物身份：

- engine SHA-256：`1b0e682dc669f08d2ce293c78870b0073de090b5fd07028762b89d8921252b54`
- cache SHA-256：`0d38c7637cb28dfdb2b053e6407ed354830f34733d41e7da338d70794d7e813f`
