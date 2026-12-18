#pragma once
#include "edge/video/model.hpp"
#include <cuda_runtime_api.h>

// 组合层可借用同帧的设备图。事件及连续 360×640 BGR 缓冲须有效至推理返回。
class YoloVideoModel : public edge::video::IModel {
public:
    virtual edge::video::ModelResult inferShared(
        const edge::video::PreparedInput& input,
        const unsigned char* shared,
        cudaEvent_t ready
    ) = 0;
};

std::unique_ptr<YoloVideoModel> makeSceneYolo(const edge::video::ModelConfig& config);
std::unique_ptr<edge::video::IModel> makeYoloModel(const edge::video::ModelConfig& config);
