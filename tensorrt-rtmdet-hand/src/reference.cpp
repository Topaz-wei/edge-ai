// 实现冻结的BGR、右下填充及CPU NMS；与Python参考使用相同阈值边界。
#include "reference.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace rtmdet {
std::vector<float> preprocess(const cv::Mat& image) {
    if (image.empty() || image.type() != CV_8UC3) {
        throw std::runtime_error("Expected nonempty BGR uint8 image");
    }
    const double ratio = std::min(320.0 / image.rows, 320.0 / image.cols);
    cv::Mat resized;
    cv::resize(
        image,
        resized,
        cv::Size(static_cast<int>(image.cols * ratio), static_cast<int>(image.rows * ratio)),
        0.0,
        0.0,
        cv::INTER_LINEAR
    );
    const std::array<double, 3> mean{103.53, 116.28, 123.675};
    const std::array<double, 3> deviation{57.375, 57.12, 58.395};
    std::vector<float> tensor(3 * 320 * 320);
    for (int channel = 0; channel < 3; ++channel) {
        for (int y = 0; y < 320; ++y) {
            for (int x = 0; x < 320; ++x) {
                const double value = y < resized.rows && x < resized.cols ?
                    resized.at<cv::Vec3b>(y, x)[channel] : 114.0;
                tensor[channel * 320 * 320 + y * 320 + x] =
                    static_cast<float>((value - mean[channel]) / deviation[channel]);
            }
        }
    }
    return tensor;
}

std::vector<std::array<double, 5>> postprocess(
    const std::vector<float>& boxes,
    const std::vector<float>& scores,
    double ratio
) {
    if (boxes.size() != scores.size() * 4) {
        throw std::runtime_error("Invalid detection shapes");
    }
    return postprocess(
        boxes.data(),
        scores.data(),
        scores.size(),
        ratio
    );
}

std::vector<std::array<double, 5>> postprocess(
    const float* boxes,
    const float* scores,
    std::size_t count,
    double ratio
) {
    if ((count && (!boxes || !scores)) || ratio <= 0 || !std::isfinite(ratio)) {
        throw std::runtime_error("Invalid detection shapes or ratio");
    }
    for (std::size_t i = 0; i < count * 4; ++i) {
        if (!std::isfinite(boxes[i])) {
            throw std::runtime_error("Nonfinite boxes");
        }
    }
    std::vector<std::size_t> order;
    for (std::size_t i = 0; i < count; ++i) {
        if (!std::isfinite(scores[i])) {
            throw std::runtime_error("Nonfinite scores");
        }
        if (scores[i] > 0.05f) {
            order.push_back(i);
        }
    }
    std::stable_sort(
        order.begin(),
        order.end(),
        [&](auto first, auto second) { return scores[first] > scores[second]; }
    );
    std::vector<std::size_t> selected;
    for (auto index : order) {
        bool suppressed = false;
        const float* candidate = boxes + 4 * index;
        for (auto kept : selected) {
            const float* other = boxes + 4 * kept;
            const float width = std::max(0.0f, std::min(candidate[2], other[2]) - std::max(candidate[0], other[0]));
            const float height = std::max(0.0f, std::min(candidate[3], other[3]) - std::max(candidate[1], other[1]));
            const float intersection = width * height;
            const float area = std::max(0.0f, candidate[2] - candidate[0]) * std::max(0.0f, candidate[3] - candidate[1]);
            const float otherArea = std::max(0.0f, other[2] - other[0]) * std::max(0.0f, other[3] - other[1]);
            const float overlap = intersection / std::max(area + otherArea - intersection, 1e-30f);
            if (overlap > 0.6f) {
                suppressed = true;
                break;
            }
        }
        if (!suppressed) {
            selected.push_back(index);
            if (selected.size() == 200) {
                break;
            }
        }
    }
    std::vector<std::array<double, 5>> result;
    for (std::size_t i = 0; i < std::min<std::size_t>(100, selected.size()); ++i) {
        const auto index = selected[i];
        if (scores[index] > 0.3f) {
            result.push_back({boxes[index * 4] / ratio, boxes[index * 4 + 1] / ratio,
                              boxes[index * 4 + 2] / ratio, boxes[index * 4 + 3] / ratio, scores[index]});
        }
    }
    return result;
}
}
