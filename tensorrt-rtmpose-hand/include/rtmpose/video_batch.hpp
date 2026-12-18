// 按检测顺序从同一帧构造姿态输入，保留逆变换所需的区域参数。
#pragma once
#include "rtmpose/reference.hpp"
#include <algorithm>
#include <stdexcept>

namespace rtmpose {
constexpr std::size_t maxBatch = 4;
constexpr std::size_t joints = 21;
struct Batch {
    std::vector<Region> regions;
    std::vector<float> tensor;
};

inline Batch prepareBatch(
    const cv::Mat& image,
    const std::vector<Region>& regions,
    std::size_t start,
    bool preparePixels = true
) {
    if (start >= regions.size()) {
        throw std::out_of_range("Invalid pose batch start");
    }
    const auto count = std::min(
        maxBatch,
        regions.size() - start
    );
    Batch batch;
    batch.regions.assign(
        regions.begin() + start,
        regions.begin() + start + count
    );
    if (!preparePixels) {
        return batch;
    }
    batch.tensor.reserve(count * 3 * 256 * 256);
    for (std::size_t i = start; i < start + count; ++i) {
        const auto crop = preprocess(
            image,
            regions[i]
        );
        batch.tensor.insert(
            batch.tensor.end(),
            crop.begin(),
            crop.end()
        );
    }
    return batch;
}
}
