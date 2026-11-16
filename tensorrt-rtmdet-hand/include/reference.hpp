// 检测模型专用整图预处理及单类别NMS；坐标均按原图恢复，不裁剪bbox。
#pragma once
#include <opencv2/core.hpp>
#include <array>
#include <vector>
namespace rtmdet {
std::vector<float> preprocess(const cv::Mat& image);
std::vector<std::array<double, 5>> postprocess(
    const std::vector<float>& boxes,
    const std::vector<float>& scores,
    double ratio
);
}
