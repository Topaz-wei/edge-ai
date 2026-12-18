#pragma once
#include "edge/video/capture_options.hpp"
#include <filesystem>
#include <vector>
#include <map>
namespace edge::video {
struct ModelConfig {
    std::string id, type;
    std::filesystem::path engine;
    std::string inputStage;
    bool graph=true;
    std::map<std::string, std::filesystem::path> auxiliaryEngines;
    bool parallel=false;
    bool poseCuda = false;
    bool detectorGraph = false;
    bool poseGraph = false;
    bool detectorPinned = false;
    bool posePinned = false;
    bool poseFixedBatches = false;
    // 0 为 CPU 参考，1 为共享图和 GPU 检测预处理，2 额外启用 GPU NMS。
    int detectorCuda = 0;
    // 仅在 GPU NMS 和 CUDA 姿态采样同时开启时生效，保留 H5.9 的默认矩阵计算路径。
    bool poseAffineCuda = true;
};
struct VideoConfig : CaptureOptions {
    int schemaVersion=1;
    std::vector<ModelConfig> models;
    bool progressLog = true;
};
VideoConfig loadConfig(const std::filesystem::path& path);
}
