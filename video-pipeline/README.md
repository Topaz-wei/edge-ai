# 公共视频流水线

C++17 / OpenCV；核心库不依赖 TensorRT、CUDA 或 YOLO。
`edge_video` 应用在组合层注册 YOLO factory，实例由配置选择。

## 配置

采用 OpenCV FileStorage YAML（保留 `%YAML:1.0`）。布尔值严格使用 `0/1`，
source/路径使用字符串。未知字段、重复 id、空 models、非法类型和数值会报错。

```yaml
%YAML:1.0
---
schema_version: 1
source: "../datasets/example.avi"
display: 0
max_frames: 100
output: "../outputs/example.mp4"
timing_csv: "../outputs/example.csv"
models:
  - id: detector_fp16
    type: yolo
    engine: "../tensorrt-yolo/engines/yolov8m_fp16.plan"
    input_stage: business
    graph: 1
  - id: detector_int8
    type: yolo
    engine: "../tensorrt-yolo/debug/trial007_sub_model22/yolov8m_int8.plan"
    input_stage: business
    graph: 0
```

路径相对于配置文件目录，与启动 cwd 无关。数字字符串（如 `"0"`）、`/dev/video*`、
`/dev/v4l/*` 作为摄像头源，URL 保留原样。数字文件名写成 `"./0"`。
`max_frames` 省略表示不限帧数，显式设置必须为正整数。
摄像头专属选项：`capture_width/capture_height` 成对，`capture_fps`、
`capture_buffers`（默认 2）为正整数，`capture_fourcc` 为四字符字符串。
实际缓冲数和请求不一致时报错，不自动改变功耗模式或频率。

所有模型初始化完成后才创建输出；已有输出和符号链接拒绝覆盖，CSV 与视频不能同路径。
新入口在 source 帧绘制结果。YOLO camera 模式在 CPU 准备阶段转换为业务图后推理，
再按实际缩放比例逆转置检测框；business 模式要求 360×640 BGR 帧。
旧 YOLO 命令由适配层提供 business 画布变换，共享视频核心不硬编码业务几何。

## 接入接口

- `IModel::prepare(const Frame&) const -> unique_ptr<PreparedInput>`：只做 CPU 准备，返回逐帧独立的数据；可与同一实例的 `infer()` 并发，不能修改共享推理缓冲或输入像素。
- `IModel::infer(const PreparedInput&) -> ModelResult`：消费准备结果，负责 GPU 提交、传输、同步和结果封装；不再执行 CPU 图像变换。同一模型的 infer 仍然串行调用。
- `Frame` 持有 `cv::Mat` 引用计数和帧号/时间戳；`PreparedInput` 保存源帧，模型可派生自己的输入类型持有图像或张量。复制 Mat 头不复制像素，调用方必须保持底层像素只读直至消费结束。
- `ModelResult` 分别存储 detection/classification，不强制所有任务返回检测框。检测框使用源帧坐标。
- 每个配置 id 创建独立模型对象；同帧各模型按配置顺序 prepare、按配置顺序 infer。
- 固定两个槽位：准备线程读帧/解码、执行 `VideoHooks::transform` 和所有模型的 prepare；主线程 infer、绘制、编码和显示。第 N+1 帧准备与第 N 帧消费交叠，槽位消费结束前不复用，不主动丢帧。
- EOF 和准备异常按帧顺序交付；退出时通知并 join 准备线程。OpenCV 的阻塞 read 无法通用地中断，退出可能需要等待正在进行的读取完成。`max_frames` 不会额外读取或准备超过上限的帧。
- `VideoHooks` 仅用于已有应用的展示变换，不是 YAML 隐含全局预处理；第一帧验证时在主线程执行，之后在准备线程执行，返回的像素必须在消费完成前保持有效、不可覆盖。
- YOLO 的 CPU 几何处理位于 `tensorrt-yolo/include/yolo_video_preprocess.hpp` 和 `src/yolo_video_preprocess.cpp`，保留转置及 INTER_AREA 缩放语义。

CSV 的 `read_ms` 拆为 `grab_ms` 和 `retrieve_ms`，保留总计且满足两项之和等于总计（CSV 舍入误差除外）。
两项是 OpenCV API 的 host wall time，包含少量调用边界开销，不是线程 CPU 时间。
在本机 OpenCV 4.5.4 的 V4L2/MJPG 路径，grab 主要是等待/取出相机缓冲；retrieve 包含 JPEG 解码、输出复制和缓冲归还。
这不是“纯等待”和“纯解码”的精确划分；其他后端（如文件的 FFmpeg）可能在 grab 内解码。
第一帧在初始化时已经读完，因此三个读取字段均为 0。

CSV 新增 `prepare_ms`（全部模型 CPU prepare）和 `queue_wait_ms`（准备好到主线程取走）。
`geometry_ms` 为兼容入口的画布变换；新入口的 YOLO 几何处理计入 `prepare_ms`。
`pipeline_ms` 和 `<id>_wall_ms` 为消费端 infer 的 host wall time，包含传输/等待/结果封装，不是纯 GPU kernel 时间。
`start_ms` 是准备线程开始处理该帧的时刻，`end_ms` 是消费完成时刻，`total_ms=end_ms-start_ms` 包括排队等待。
相邻帧时间区间可以重叠，不能用 `1000/mean(total_ms)` 代表吞吐；吞吐看 actual processing FPS/QPS，Full loop EMA 是消费循环间隔。
第一帧读取、画布变换及验证仍是初始化，排除在稳态计时外；第一次模型 prepare/infer 包含在计时内，未做 warmup。
frame age 仅在相机时间戳通过校验时有效，否则为 -1。完成帧龄从相机时间戳算至本帧消费完成，不代表光学端到端显示延迟。
`read_age_ms - retrieve_ms` 近似 grab 返回时的帧龄，`completion_age_ms - read_age_ms` 为读出后处理耗时。grab 等待可能跨越相机时间戳，不能再加到帧龄上。

[H5.10.5 采集对照](../docs/benchmarks/2026-12-18-h5105.md)记录了本机 1280×720 MJPG 的采集缓冲、驱动序号与解码时序。建议保留 `capture_buffers: 2`。设为 1 时相机协商仍为 30 FPS，实收约 15 FPS。此开关控制 V4L2 缓冲，不改变应用的两个准备槽位。
计时数据在内存中累计并在结束时保存，长时间不限帧运行时请留意 CSV 内存使用。

独立核心测试：`cmake -S video-pipeline -B video-pipeline/build && cmake --build video-pipeline/build && ctest --test-dir video-pipeline/build --output-on-failure`。
`test_video_model` 需要 GPU 和已存在的 YOLO engine，故不自动放入 CPU CTest。

## Engine 审计与可选元数据

YOLO 适配器启动时记录 engine SHA-256、实际输入输出名称/形状、FP32 I/O、
TensorRT/CUDA 运行时版本、GPU 名称/计算能力以及预处理版本/源码哈希。
这只在初始化时执行，不进入逐帧路径。

若 engine 为 `model.plan`，可放置 `model.plan.meta.yaml`：

```yaml
%YAML:1.0
---
engine_sha256: "替换为构建产物的真实 SHA-256"
tensorrt_version: "8502"
cuda_runtime_version: "11040"
input_shape: "[1x3x640x640]"
output_shape: "[1x84x8400]"
io_dtype: "float32"
```

sidecar 存在时必须包含 engine_sha256；其余字段按需声明，所有值必须为字符串，
每个声明必须与当前实测值严格一致。完整字段名见启动日志；未知或重复字段也会报错。
版本数值仅为本机示例，不能替代实际构建环境。没有 sidecar 的旧 engine 不伪造历史元数据，
仍通过实际反序列化、I/O 检查并记录当前信息。此处采用保守的精确匹配策略，
不会自动推断跨 TensorRT 版本或 GPU 的兼容模式。
审计 helper 使用 OpenSSL Crypto，公共 TensorRT runtime 仍仅依赖 TensorRT/CUDA。

配置整数字面量限定为有符号 32 位范围；在交给 FileStorage 前检查，防止解析时溢出。
模型可实现 `validateFrame`，第一帧会在创建输出前经过所有模型验证，避免错误几何留下空视频。
跨行 quoted scalar 不属于本配置格式；路径等字符串请写在单行上。普通未引用字符串中
的 apostrophe 不会影响后续数值检查。

## 同帧人体与手部姿态

从仓库根目录执行。使用现有 engine，原单 YOLO 配置仍可独立运行。

```bash
cmake -S . -B build-shared -DEDGE_BUILD_VIDEO=ON -DEDGE_BUILD_YOLO=ON \
    -DEDGE_TRT_BUILD_BUILDER=ON -DEDGE_BUILD_RTMDET=ON -DEDGE_BUILD_RTMPOSE=ON
cmake --build build-shared -j4
build-shared/tensorrt-yolo/edge_video configs/person-hands.yaml
```

[示例配置](../configs/person-hands.yaml)使用 /dev/video8、1280×720、MJPG、30 FPS，开启预览，关闭录像。省略 `max_frames` 后持续采集，在预览窗口按小写 `q` 或 `Esc` 退出。
实时默认采用 H5.8，设置 `parallel: 1`、`graph: 1`、`detector_cuda: 1`、`pose_cuda: 1` 和顶层 `progress_log: 0`。
业务图只上传一次。GPU 准备检测输入，CPU 执行 NMS 和仿射矩阵计算，GPU 采样 ROI 并提取关键点峰值。
仅 YOLO 启用 Graph。姿态使用单个动态实例，手部结果使用普通内存。
实时配置省略 `timing_csv`，可重复启动，已有 CSV 会保留。计时数据会在内存中逐帧累积，退出时才写入文件。需要采样时可使用[基准配置](../configs/person-hands-benchmark.yaml)，默认关闭预览、采集 900 帧，每次运行前将 `timing_csv` 指向尚不存在的新文件。
启动后检查 `Detector CUDA mode=1`、`Pose processing CUDA` 和 `Hand graphs detector=0 pose_batches=0`。
[H5.10.4 实测](../docs/benchmarks/2026-12-18-h5104.md)中，实时默认组的平均帧龄为 58.85 ms。固定回放若优先考虑吞吐，可使用[回放配置](../configs/person-hands-replay.yaml)，将 `source` 指向已有的 360×640 业务视频，并保持 `detector_graph: 1`，确认日志为 `Hand graphs detector=1 pose_batches=0`。恢复 H5.6 时将 `detector_cuda` 和 `detector_graph` 都设为 0。

如需关闭预览，设 `display: 0`。若输入已是 360×640 BGR 业务视频，改用
`input_stage: business`，设置视频路径并移除所有 `capture_*` 参数。

- `type: person_hands` 将三个 engine 作为一个组合调度。主 `engine` 为 YOLOv8m INT8，
  `graph` 仅控制 YOLO。辅助项 `detector` 为 RTMDet-Hand FP16，
  `pose` 为 RTMPose-Hand INT8 + FP16。该混合精度版本的[历史数值验收未通过](../tensorrt-rtmpose-hand/docs/int8-fp16-fallback.md)，用于集成验证。
- 可在 `person_hands` 模型下分别设置 `detector_graph: 1` 和 `pose_graph: 1`，省略时为 0。前者也支持 `person_hand_boxes`。
  RTMDet 启动时捕获一张静态推理图。RTMPose 按批次 1 到 4 分别加载独立 Runner，共用手部流和姿态图像缓冲。
  这会增加启动工作量和设备内存占用。图只包含 TensorRT 推理，预后处理与传输仍在图外。
  初始化失败时对应分支记录 `Graph fallback` 并尝试普通提交。姿态图任一批次失败时整组退回单实例。运行中回放失败会直接报错，避免重复执行。
  日志 `Hand graphs detector=1 pose_batches=4` 表示检测图与四个姿态批次图均已就绪。
- 在 `person_hands` 下设置 `pose_fixed_batches: 1` 和 `pose_graph: 0` 可单独启用固定批次。
  启动时为批次 1～4 分别加载并预热一个 Runner，每批只选用对应实例，仍共用手部流。
  日志应同时出现 `Pose runners=4` 和 `pose_batches=0`。额外实例初始化失败时记录 `RTMPose fixed fallback` 并尝试单实例动态执行。
  默认两项均为 0。设置 `pose_graph: 1` 时始终按批次加载四个实例并捕获图，优先于固定批次开关。
  [H5.10.2 对照](../docs/benchmarks/2026-12-18-h5102.md)记录了切换耗时和启动成本。
- 准备线程只做一次转置和面积缩放，两个检测器共享同一帧的只读业务图。
  省略 `parallel` 或设为 0 时顺序执行，
  `parallel: 1` 通过常驻工作线程提交 YOLO，主线程连续执行手部检测、ROI 准备和姿态推理，最后汇合。
  YOLO 独占一个应用流。RTMDet 持有另一条流，RTMPose 借用它。并发提交不保证 GPU 内核重叠。
- 消费线程在检测后将手框与业务图求交，跳过空框，再由姿态分支
  用原业务图和手框构造 256×256 ROI。无手时跳过姿态推理，多于四只手时按检测顺序分批。
  每只手的 21 个关键点和 20 条骨架边附在对应检测结果中。框和关键点统一回映到源帧。
  当前保留所有人的手，不推断驾驶员归属。
- `person_hands` 省略 `pose_cuda` 时按 0 处理，保留 CPU 参考预后处理。设置为 1 后，
  GPU 完成仿射采样、颜色转换、归一化及 SimCC 峰值提取。坐标回映保留在 CPU。
  此开关与 `parallel` 独立，不增加应用流。推荐性能对照使用 `parallel: 1` 并在顶层设置 `progress_log: 0`。
  GPU 采样异步提交，比较姿态阶段请用 `scene_roi_prepare_ms + scene_rtmpose_ms`，含批次形状切换和同步。
- CSV 中 `scene_yolo_ms`、`scene_rtmdet_ms`、`scene_roi_prepare_ms`、
  `scene_rtmpose_ms`、`scene_mapping_ms` 为消费端各阶段的主机墙钟耗时。
  RTMDet 的 CPU 输入准备计入 `prepare_ms`，GPU 输入准备计入 `scene_rtmdet_ms`。并发时人体分支与手部分支耗时可能重叠，整体消费看 `pipeline_ms`。
  `scene_person_count`、`scene_hand_count`、`scene_pose_batches` 分别是人数、手数和姿态调用次数。

### H5.8、H5.9A 与 H5.9 的设备图共享

在 `person_hands` 或 `person_hand_boxes` 模型下配置 `detector_cuda`。它独立于 Graph 开关。

| 值 | RTMDet 预处理 | 检测后处理 | `pose_cuda: 1` 时的姿态输入 |
|---|---|---|---|
| 0（省略时） | 准备线程 CPU | CPU | 有手时另传原图，CPU 计算矩阵 |
| 1（H5.8，仓库实时配置） | GPU | CPU | 共享原图，CPU 计算矩阵 |
| 2 并设 `pose_affine_cuda: 0`（H5.9A） | GPU | GPU 过滤、NMS 与裁剪 | 共享原图，CPU 从回传的框计算矩阵，GPU 采样 |
| 2（H5.9） | GPU | GPU 过滤、NMS 与裁剪 | 共享原图，从设备框计算仿射矩阵 |

仅当 `detector_cuda: 2` 且 `pose_cuda: 1` 时可显式配置 `pose_affine_cuda`。省略时沿用 H5.9 的设备矩阵计算，设为 1 效果相同。
H5.9A 只改变仿射矩阵的计算位置，仍在 GPU 上进行采样、归一化及 SimCC 峰值提取。启动日志会输出 `Pose affine CPU` 或 `Pose affine CUDA`。
[H5.10 实测](../docs/benchmarks/2026-12-18-h510.md)区分了主机同步开销与设备执行时间。

模式 1 和 2 在消费入口将 360×640 BGR 复制到锁页暂存区，通过手部流上传一次并记录事件。
YOLO 流等待事件后把图复制到自己的设备工作区，再原地应用遮罩。检测与姿态读取未修改的图。
两个分支汇合后才复用缓冲。模式 2 仍回传紧凑的检测结果，CPU 用手数确定姿态批次、封装结果和回映坐标。
若关闭 `pose_cuda`，姿态仍使用 CPU 参考预后处理。两种新模式都不增加应用流。

`scene_shared_upload_ms` 计入 `pipeline_ms`，包括主机暂存复制和异步上传提交，模式 0 为零。它不代表设备传输的完整耗时。
比较不同模式时应同时查看 `prepare_ms`、`pipeline_ms`、相邻完成间隔和摄像头帧龄。

### H5.10.3 手部结果回传

两个可选开关位于模型配置内，均默认关闭。可分别启用。

| 开关 | 启用条件 | 锁页回传内容 |
|---|---|---|
| `detector_pinned: 1` | `detector_cuda: 1` 或 `2` | CPU NMS 使用的坐标和置信度，或 GPU NMS 后的紧凑结果 |
| `pose_pinned: 1` | `person_hands` 且 `pose_cuda: 1` | 各手 SimCC 的峰值与索引 |

两种内存均在模型初始化时分配，跨帧复用。请求锁页而分配失败会报错。启动日志 `Pinned results detector=1 pose=0` 表示仅检测结果使用锁页内存。
这些开关不改变业务图上传、YOLO、批次策略或同步点。CPU 读取结果前仍需等待手部流，下一批才能复用缓冲。
[H5.10.3 对照](../docs/benchmarks/2026-12-18-h5103.md)同时统计了拷贝调用、流同步及整帧延迟。

### 回归验证

[H5 v1.0.0 工程基线](../docs/h5-v1.0.md)汇总构建条件、三套配置、时序图和验收范围。根目录启用三模型和 BUILD_TESTING 后，`h5_profiles` 会通过配置解析器核对预览、计时和回放的输入几何、引擎路径及 Graph 开关。

`ctest --test-dir build-shared --output-on-failure` 覆盖配置、双缓冲和 ROI 分批。
启用 BUILD_TESTING 后，在 Jetson 上从仓库根目录执行 `build-shared/test_cuda_pose` 对照批次 1 到 4 的 ROI 张量和合成峰值。
执行 `build-shared/test_cuda_hands` 对照设备端检测输入、NMS 边界和姿态输入。
再执行 `build-shared/test_person_hands` 检查串行、并发及 CUDA 姿态路径。
它用 OpenCV imread 读取 46 张开发图，对照独立 YOLO 和
`tensorrt-rtmdet-hand/validation/h1-h2/fp16-image/` 的冻结检测结果，
逐点比较串行和并发输出，并用合成相机帧验证坐标回映、用灰帧及注入的 0～5 个手框验证空结果、Graph 回放与跨批次调度。
使用 FFmpeg 回放 JPEG 序列时解码像素可能不同，精确对照应使用上述逐图入口。

### H5.4 双检测对照

将 `person_hands` 改为 `person_hand_boxes`，并删除 `auxiliary_engines.pose`、`pose_cuda`、`pose_graph` 和可选的 `pose_fixed_batches`、`pose_pinned`，即可只加载人体和手部检测器。
此模式保留手框与手数，跳过 ROI 和姿态推理。完整实验的 A～D 配置由
[基线脚本](../scripts/benchmark_h54.py)生成，详见[测试报告](../docs/benchmarks/2026-12-17-h54.md)。


### H5.5 并发检测时间线

`parallel: 1` 为每个组合实例创建一个 YOLO 工作线程。`ModelSet` 调用 `consume()` 处理完整帧。组合实例在主线程执行手部分支，完成所有姿态批次后才取 YOLO 结果。
主线程发生异常时仍等待后台任务，不会提前复用槽位。串行模式不创建该工作线程。
[Nsight Systems 实测和复现方法](../docs/benchmarks/2026-12-17-h55.md)记录了 GPU 内核重叠、主机调度和无跟踪性能。

[H5 阶段计划](../docs/h5-plan.md)记录后续调度修改与各阶段验证依据。

### H5.5.3 实时诊断

顶层 `progress_log` 取 0 或 1，默认 1。设为 0 时跳过首帧和每 30 帧的进度输出及同步刷新，保留启动信息、错误、结束汇总和计时 CSV。对实时延迟敏感时建议设为 0。

普通配置入口在 CSV 追加以下字段，旧兼容入口的表头不变。所有时间都使用主机墙钟。

- 对组合 id 为 scene 的模型，`scene_yolo_end_ms`、`scene_hand_end_ms` 从同一帧的组合消费起点计至相应分支返回。手部分支包含检测、ROI、全部姿态批次及结果封装。两者之差的绝对值为 `scene_branch_gap_ms`，`scene_yolo_last` 为 1 表示 YOLO 更晚。
- `scene_join_pending` 为 1 表示主线程检查 YOLO 的 future 时结果尚未就绪。`scene_join_wait_ms` 单独计量此时的 wait 调用，已就绪或串行时为 0。完成时差与实际等待可不同，包括线程切换、结果封装及 future 发布开销。
- `acquire_ms` 包含主线程等待下一帧就绪和取得槽位的时间。`queue_wait_ms` 从生产者将帧准备好到消费者取走计时，可能与上一帧的消费、日志或释放重叠。
- `bookkeeping_ms` 记录消费结束到进度输出前的统计工作。`progress_logged` 标记本帧是否输出，`progress_write_ms` 包含格式化及写入换行符，`progress_flush_ms` 单独记录显式刷新，`release_ms` 包含清理槽位与通知生产者。这些操作发生在本帧 `end_ms` 之后，分析相邻完成间隔时应使用上一帧对应字段。

实验程序和统计方法见 [实时稳定性与关键路径分析](../docs/benchmarks/2026-12-17-h553.md)。
