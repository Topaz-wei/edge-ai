// 检测模型专用整图预处理及单类别NMS；坐标均按原图恢复，不裁剪bbox。
#pragma once
#include <opencv2/core.hpp>
#include <array>
#include <vector>
namespace rtmdet {
// 回传缓冲包含 count 个四坐标框及对应分数，调用期间只读。
std::vector<std::array<double, 5>> postprocess(
    const float* boxes,
    const float* scores,
    std::size_t count,
    double ratio
);
std::vector<float> preprocess(const cv::Mat& image);
std::vector<std::array<double, 5>> postprocess(
    const std::vector<float>& boxes,
    const std::vector<float>& scores,
    double ratio
);
}
