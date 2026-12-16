# H5.1 同帧双检测与手部姿态离线集成

2026-12-16。三个模型有两条检测分支。YOLO 没有返回人框时，手检和 Pose 仍执行。逻辑依赖如下，当前 C++ 离线程序在同一线程依次调用三个 Runner，未测 GPU 并发。

```text
同一幅完整业务帧 BGR 360×640
├── YOLO Person ───────────────── 人框 ─┐
├── RTMDet Hand ───────────────── 手框 ─┴─ 帧内人手归属候选
│                                  │
└── 原帧 ─────────────────────── 按手框裁剪 ── RTMPose 21 点
```

- 业务帧是开发集原图。YOLO 单独做遮罩和左右填充，输入 RGB 640×640。Person 类别 0，置信度 ≥ 0.7，NMS IoU 0.7。沿用 configs/yolo-video.yaml 的 YOLO INT8 引擎和离线 CPU 后处理。
- RTMDet 直接读取未遮罩的整张业务帧，使用冻结的 BGR 320×320 预处理，分数 > 0.3，NMS IoU 0.6。原图坐标下裁到有效图像边界，过滤零面积框。
- RTMPose FP32 每只手单独推理，沿用 H4.3 的长边 1.25 倍正方形仿射裁剪与 RGB 256×256 输入。零手帧跳过 Pose。三组模型均在帧循环外加载，不使用人工框作为运行时输入。
- 输出按帧保留人框和手框。person_candidates 列出包含手框中心的所有人框下标，从 0 开始，只在当前帧有效。空数组代表未关联，多个候选保留歧义。该规则是联调假设，不能确认驾驶员身份。每个关键点为原图 x、y、分数和有效标记。

## 开发集实测

[核对结果和哈希](../benchmarks/h5-offline.json)。Jetson AGX Orin，基线 2f32f739cfc188db8c09dffe66ed9f3dd32fb357 加工作区 H3/H4 和本轮 CMake、组合入口与验证脚本。46 张静态图，两个方案的 YOLO 输出逐帧相同，14 帧有 1 个人框，32 帧无人框。未标注人框，无法据此计算人员召回率。

| 手检引擎 | 手框 / Pose 数 | 单一人框候选 | 无候选且该帧无人框 | 零手帧 | 相对 H4.3 关键点最大绝对差 |
|---|---:|---:|---:|---:|---:|
| 原始 FP16 | 55 | 15 | 40 | 1 | 0 |
| P0 | 58 | 16 | 42 | 0 | 0 |

按帧核对手框与分数，绝对容差 1e-6。全部 113 个结果都能唯一配到 H4.3 对应方案的驾驶员命中，逐点复核坐标、分数和有效标记。若在无人框时跳过手检，本批 FP16 会丢掉 40/55 个命中。单一人框候选也不保证归属正确。未出现多候选帧，尚未验证多人遮挡归属。

本轮只验证功能，无摄像头帧率、显示、预热和计时。TensorRT 日志提示跨设备型号使用引擎的风险。未接入实时采集或最终验证。下一步检查未出人框的帧和 YOLO 业务遮罩，再决定驾驶员归属规则，保留未关联手的独立结果。

## 复现

在仓库根目录执行，需本地已有引擎和 H4.3 结果。原始输出在忽略目录，程序拒绝覆盖。已有输出可以只运行最后一条核对命令。

```bash
cmake -S . -B build-h5 -DCMAKE_BUILD_TYPE=Release -DEDGE_BUILD_RTMDET=ON -DEDGE_BUILD_RTMPOSE=ON -DEDGE_BUILD_VIDEO=OFF -DYOLO_BUILD_CUDA_PIPELINE=OFF
cmake --build build-h5 --target edge_hand_pose -j4
hand=tensorrt-rtmdet-hand
person=tensorrt-yolo/debug/trial007_sub_model22/yolov8m_int8.plan
pose=tensorrt-rtmpose-hand/engines/rtmpose_hand_fp32.engine
mkdir -p "$hand/experiments/h5"
build-h5/edge_hand_pose "$person" "$hand/engines/rtmdet_hand_fp16.engine" "$pose" "$hand/validation/h0/cases.json" "$hand/experiments/h5/fp16.json"
build-h5/edge_hand_pose "$person" "$hand/experiments/h3_selective_fp16/backbone/model.engine" "$pose" "$hand/validation/h0/cases.json" "$hand/experiments/h5/backbone.json"
/home/ssd/anaconda3/envs/py38/bin/python scripts/verify_h5.py
```
