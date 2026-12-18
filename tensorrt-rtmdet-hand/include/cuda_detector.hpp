// RTMDet-Hand 的固定业务图入口。只读设备图和裁剪框借给同帧的其他模型使用。
#pragma once
#include "edge/trt/runner.hpp"
#include "edge/trt/result_buffer.hpp"
#include <opencv2/core.hpp>

namespace rtmdet {
struct Hand {
    cv::Rect2f box;
    float score;
};

class CudaDetector {
public:
    explicit CudaDetector(
        edge::trt::Runner& runner,
        bool pinned = false
    );
    ~CudaDetector();
    CudaDetector(const CudaDetector&) = delete;
    CudaDetector& operator=(const CudaDetector&) = delete;

    void upload(const cv::Mat& image);
    const unsigned char* image() const;
    cudaEvent_t ready() const { return ready_; }
    // 框为业务图上裁剪后的 x、y、宽、高，按得分稳定降序，仅 GPU NMS 后有效。
    const float4* boxes() const;
    void prepare();
    std::vector<Hand> finish(bool gpuNms);

private:
    struct Storage;
    struct Results;
    edge::trt::ResultBuffer<Results> results_;
    edge::trt::Runner& runner_;
    Storage* device_ = nullptr;
    unsigned char* staging_ = nullptr;
    cudaEvent_t ready_ = nullptr;
};
}
