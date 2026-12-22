# edge-ai

Jetson 上的模型量化、TensorRT 推理与视觉验证工作区。

## H5 三模型推理 v1.0.0

[部署、架构、时序与版本回归](docs/h5-v1.0.md) · [实施计划与实验索引](docs/h5-plan.md)

实时使用 H5.8，同帧业务图上传一次，两条应用流分别处理人体和手部。RTMDet 给出手框，RTMPose 从原业务图采样手部区域。实时只开启 YOLO Graph，固定视频回放额外开启 RTMDet Graph。

| 用途 | 配置 | 运行方式 |
|---|---|---|
| 摄像头预览 | [person-hands.yaml](configs/person-hands.yaml) | 持续运行，按 q 或 Esc 退出 |
| 摄像头计时 | [person-hands-benchmark.yaml](configs/person-hands-benchmark.yaml) | 无显示，900 帧后写 CSV |
| 业务视频回放 | [person-hands-replay.yaml](configs/person-hands-replay.yaml) | 无显示，读取 360×640 业务视频至文件结束 |

标签 `h5-v1.0.0` 对应三模型工程基线。请单独准备模型和视频资产。[RTMPose 混合精度数值验收](tensorrt-rtmpose-hand/docs/int8-fp16-fallback.md)尚未通过，[USB 周期性长尾](docs/benchmarks/2026-12-21-h5108.md)仍待独立验证。

## 模块职责

| 目录 | 职责 |
| --- | --- |
| `trt-runtime/` | 与模型无关的 engine 加载、Tensor 信息、buffer/stream、推理和 CUDA Graph |
| `video-pipeline/` | 配置解析、视频采集、双缓冲、模型调度、绘图、录像和计时 |
| `configs/` | 部署组合，路径相对于配置文件目录解析 |
| `tensorrt-yolo/` | YOLO 量化、固定业务预处理、检测后处理、适配器与验证 |
| `tensorrt-rtmdet-hand/` | 手部检测、预处理和 NMS |
| `tensorrt-rtmpose-hand/` | 手部姿态、ROI 采样与 SimCC 解码 |
| `tensorrt-resnet/` | ResNet 量化与推理；固定输入路径已复用公共 runtime |
| `cmake/` | 公共依赖发现 |
| `datasets/` | 共享数据；模型目录保存样例或引用，避免复制大型数据集 |

依赖方向为：视频应用 → 模型适配器 → 公共 runtime。视频核心通过接口调用适配器，
不包含 YOLO 算法。公共 runtime 不依赖 OpenCV。
默认构建提供单 YOLO 视频入口。启用两个手部模块后，可运行[同帧人体检测、手部检测与姿态估计](video-pipeline/README.md#同帧人体与手部姿态)。

## 构建

三模型运行需要显式开启两个手部模块。以下命令从仓库根目录执行，启动前核对摄像头编号、引擎路径和图形会话。

```bash
cmake -S . -B build-shared -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
    -DEDGE_BUILD_VIDEO=ON -DEDGE_BUILD_YOLO=ON -DYOLO_BUILD_CUDA_PIPELINE=ON \
    -DEDGE_TRT_BUILD_BUILDER=ON -DEDGE_BUILD_RTMDET=ON -DEDGE_BUILD_RTMPOSE=ON
cmake --build build-shared -j4
ctest --test-dir build-shared --output-on-failure
build-shared/tensorrt-yolo/edge_video configs/person-hands.yaml
```

仅需 YOLO 视频和 ResNet 时可使用独立构建目录。

```bash
cmake -S . -B build-yolo-resnet -DCMAKE_BUILD_TYPE=Release -DEDGE_BUILD_RESNET=ON
cmake --build build-yolo-resnet -j4
ctest --test-dir build-yolo-resnet --output-on-failure
```

CMake 构建不会生成或更改 TensorRT engine。
模型目录原有独立 CMake 入口保留。只构建 runtime：

```bash
cmake -S . -B build-runtime-only \
  -DEDGE_BUILD_YOLO=OFF -DEDGE_BUILD_RESNET=OFF -DEDGE_BUILD_VIDEO=OFF
cmake --build build-runtime-only -j4
```

关闭 `EDGE_BUILD_VIDEO` 可排除视频/GUI 库；YOLO 的 CUDA 路径由
`YOLO_BUILD_CUDA_PIPELINE` 控制，视频适配需要开启 CUDA 路径。

## 单 YOLO 视频验证

```bash
build-yolo-resnet/tensorrt-yolo/edge_video configs/yolo-video.yaml
```

示例读取 `/dev/video8`，预览最多 900 帧。默认写入 `outputs/yolo-video-headless.csv`，重复运行前请修改 `timing_csv` 或关闭计时。使用前按实际来源设置 `source` 与
`input_stage`；原始相机输入采用 YOLO 历史转置规则，不能自动猜测方向。
离线视频及多模型配置见 [video-pipeline](video-pipeline/README.md)。
旧 `yolo_video_cuda` 命令仍可用，保持 business 画布、参数与 CSV 列。

## 模型目录约定

- `apps/`：可执行程序入口；`include/src`：可复用接口与实现；`tests`：验证。
- `configs/scripts`：模型设置与准备/构建/评测工具；`docs`：说明。
- `models`：源权重/ONNX；`engines`：部署引擎；`calibration`：校准清单、配置、说明。
- `data`：小样例或数据集引用；`benchmarks`：可复现精度/性能报告。
- `build/cache/logs/debug/profiles`：按需生成的产物，不强制创建空目录；profiles 指性能分析产物。

engine 仍保存在模型原路径，不因本次提取而重建。每个模型的校准预处理和量化策略
属于模型自身，公共 runtime 不决定这些行为。

新增模型：实现 `edge::video::IModel`、验证 engine I/O 和预后处理、注册 factory，
为结果提供原帧坐标与真实标签，再添加 YAML 实例。顶层模型按顺序处理同一帧，
组合模型 `person_hands` 在内部调度并发检测与手部姿态级联。动态 `.so` 插件尚未实现。

[回归记录](tensorrt-yolo/benchmarks/shared-runtime/README.md)
