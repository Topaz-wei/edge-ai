// 手部姿态的 CUDA 图像采样和 SimCC 峰值提取，借用 RTMPose Runner 的流与张量。
#pragma once
#include "edge/trt/runner.hpp"
#include "edge/trt/result_buffer.hpp"
#include "rtmpose/video_batch.hpp"

namespace rtmpose {
class CudaPose {
public:
    explicit CudaPose(
        cudaStream_t stream,
        bool pinned = false
    );
    ~CudaPose();
    CudaPose(const CudaPose&) = delete;
    CudaPose& operator=(const CudaPose&) = delete;

    // 同一帧只上传一次。首批及后续批次均直接写入已设置形状的设备输入。
    void upload(const cv::Mat& image);
    void prepare(
        edge::trt::Runner& runner,
        const std::vector<Region>& regions,
        const unsigned char* sharedImage = nullptr,
        const float4* deviceBoxes = nullptr
    );
    // 对已提交的推理结果提取峰值并同步，返回与 CPU decode 相同的六列。
    std::vector<double> decode(
        edge::trt::Runner& runner,
        const std::vector<Region>& regions
    );

private:
    struct Storage;
    struct Results;
    edge::trt::ResultBuffer<Results> results_;
    cudaStream_t stream_;
    Storage* device_ = nullptr;
};
}
