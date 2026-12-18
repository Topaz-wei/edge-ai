# TensorRT runtime

`edge_trt_runtime` 是 C++17 公共库，仅依赖 TensorRT runtime 和 CUDA runtime。
`edge::trt::Runner` 独占 engine 和 context，默认自建 CUDA stream，不可并发调用；模型预后处理不属于本库。ONNX 构建由本目录独立的 `edge_trt_builder` 提供，推理目标不链接 parser。

支持显式 batch、一个输入、一个或多个具名输出，以及 FP32 linear device I/O。
内部 FP16/INT8 计算仍可使用，但非 FP32 I/O、host I/O、shape tensor、隐式 batch、多输入及数据依赖输出明确拒绝。

## 流所有权

`Runner(enginePath, profileIndex, externalStream)` 接受同一设备上的外部 CUDA 流。传入非空句柄时只借用，传入 nullptr 或省略该参数时由 Runner 创建和销毁流。
借用期间持有者必须保持流有效，先销毁借用者，再释放流。共享流的 Runner 仍有独立的 context、事件和设备缓冲。
调用方应将共用同一流的操作串行化，尤其是 profile 切换、形状变更、图捕获和析构。同步操作会等待该流此前提交的全部工作。

## 动态形状与 profile

构造函数 `Runner(enginePath, profileIndex=0)` 枚举 I/O，读取 engine shape，并在所有 profile 的 MAX 输入下解析输出容量；设备缓冲按这些容量的最大值一次分配。随后选中指定 profile，默认实际形状为该 profile 的 OPT。

调用 `setInputShape(dims)` 后，从 context 重新解析各输出的实际 shape 与 `activeBytes`。只有有效数据参与传输，`capacityBytes` 和设备指针不随 batch/profile 切换而改变。`selectProfile(index)` 同步本 stream 后切换，并恢复该 profile 的 OPT 输入。第一版适用于输出体积由 profile MAX 输入界定的网络；若某次实际输出超过容量则报错，不扩容或越界访问。

`tensorInfo(name)` 返回名字、mode、dtype、engineShape、当前 shape、activeBytes、capacityBytes；`deviceTensor(name)` 按名字取得设备地址。未知名称、非法 rank、非正维度、固定维度不符及 profile 越界会报错。context 设置失败后需再次设置有效形状，禁止继续使用过期状态。

`inferNamed(input, timings)` 返回 `map<string, vector<float>>`，每个输出按名称访问。函数同步执行；异常时等待已提交的传输完成后才销毁主机缓冲。实例中所有设备提交与 profile 设置使用同一个 stream。

## 旧接口与 CUDA Graph

原 `infer()`、`inputInfo()`、`outputInfo()`、`inputElements()`、`outputElements()`、`deviceInput()`、`deviceOutput()` 保留。所有单输出相关 API 在多输出 engine 上明确报错，不取“第一个输出”。

`enqueueDevice()` 无主机复制或同步，调用方负责在本 stream 准备输入和消费输出。
`prepareGraph()` 支持静态 engine 和动态 engine 的当前已解析形状。调用时会清零输入、普通提交一次并同步，再捕获 `enqueueV3`。请在写入实际输入前准备图。
`enqueueDevice(true)` 和 `inferNamed(input, nullptr, true)` 回放已准备的图。后者仍在图外执行传输与同步。未准备图时请求回放会报错。
调用 `setInputShape` 或 `selectProfile` 成功后旧图失效，必须重新准备。每个 Runner 最多保留一张图。若需交替回放不同批次，可为每个批次持有独立 Runner 并保持其形状、context 和设备地址不变。

## 构建与验证

独立构建：

```bash
cmake -S trt-runtime -B trt-runtime/build
cmake --build trt-runtime/build -j4
ctest --test-dir trt-runtime/build --output-on-failure
```

真实动态多输出 GPU 测试（需要 Jetson GPU 权限）：

```bash
build-shared/trt-runtime/test_dynamic_runner /tmp/edge-dynamic-fixture.plan
```

覆盖双输出名称和值、两个 profile、batch 切换、容量/地址稳定、错误输入、非法 rank、旧 API 误用、动态形状 Graph 回放及旧图失效、非 FP32 I/O 拒绝及实例重复创建/销毁。TensorRT 8.5 的 `getProfileShape(name, 1, ...)` 会输出内部 binding 索引修正警告；本库未用 binding 顺序推断输出语义。

已有模型回归通过 `bash scripts/test_runtime_legacy_gpu.sh` 执行，使用历史固定 engine、输入与输出基线，验证 ResNet/YOLO raw 逐字节一致及 YOLO 静态 Graph 开关一致性。RTMPose 实测见 [FP32 阶段报告](../tensorrt-rtmpose-hand/docs/trt-fp32-baseline.md)。


## 公共 C++ engine 构建

`edge_trt_builder` 与 `edge_trt_runtime` 分开链接，通过
`edge/trt/builder.hpp` 的 `BuildOptions` / `buildEngine()` 提供 ONNX 解析、
具名 FP32 I/O 契约检查、一个 optimization profile、workspace、精度开关和 engine 序列化。
默认 workspace 为 2 GiB；输出已存在时拒绝覆盖。输出 I/O 限定为 FP32 linear，内部允许低精度计算。

精度选项为 `FP32`、`FP16`、`INT8`。FP16 允许 TensorRT 使用 FP32 fallback。
INT8 必须提供非空 `IInt8Calibrator*` 以及每个输入的 calibration shape；校准器由调用方持有，
生命周期必须覆盖整个构建。公共库不负责图片、裁剪、归一化或校准 cache 的数据身份策略。
RTMDet 已通过公共 Builder 完成真实 INT8 构建；精度结论见模型目录的 [H3 报告](../tensorrt-rtmdet-hand/docs/h3-int8.md)。构建成功与精度通过是两项独立检查。

`BuildOptions::configureNetwork` 是可选同步回调，在 ONNX 解析成功后、I/O 契约检查前执行；默认空回调保持原行为。
模型模块可通过它按名称设置 `ITensor::setDynamicRange()`，并自行负责目标清单、范围来源与应用审计。
回调不得将 network / Tensor 指针保存到 `buildEngine()` 返回之后。后续仍执行原有 I/O 检查；
设置成功不代表最终所有目标都使用 INT8，调用方还需核验 Inspector 和真实输出。
RTMDet 的 D1/D2 实现位于 `tensorrt-rtmdet-hand/apps/build_range_intervention.cpp`，公共库不读取模型专用 JSON 或 cache 元数据。

仅部署推理程序时可配置 `-DEDGE_TRT_BUILD_BUILDER=OFF`，避免依赖 ONNX parser。
RTMPose 构建入口要求该选项为 ON。现有 YOLO/ResNet 构建入口未在本轮迁移。
RTMPose 的调用示例：

```bash
cmake --build build-shared --target rtmpose_build -j4
bash tensorrt-rtmpose-hand/scripts/build_fp16_engine.sh
```

构建参数检查由 `test_builder_options` / CTest `builder_options` 验证；
真实 RTMPose 验证运行 `bash tensorrt-rtmpose-hand/scripts/run_fp16_validation.sh`。
精度门槛未通过时验证脚本返回非零，同时保留详细报告。
