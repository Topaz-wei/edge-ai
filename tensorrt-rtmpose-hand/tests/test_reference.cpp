// 本测试覆盖 C++ 解码的平均分、并列峰值、无效点和 ROI 几何边界。
#include "rtmpose/video_batch.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
int main() {
    const auto region = rtmpose::makeRegion({20, 70, 180, 230});
    if (region.center.x != 100 || region.center.y != 150 || region.scale != 200) {
        throw std::runtime_error("ROI geometry mismatch");
    }
    std::vector<float> x(21 * 512, 0);
    std::vector<float> y(21 * 512, 0);
    x[20] = 0.8F;
    y[40] = 0.2F;
    x[512 + 5] = x[512 + 9] = 0.6F;
    y[512 + 7] = y[512 + 10] = 0.4F;
    const auto points = rtmpose::decode(
        x,
        y,
        {region}
    );
    if (points[0] != 10 || points[1] != 20 || std::abs(points[4] - 0.5) > 1e-7 ||
        points[6] != 2.5 || points[7] != 3.5 || points[12] != -0.5 ||
        points[14] != -0.390625 || points[15] != 49.609375 || points[17] != 0) {
        throw std::runtime_error("SimCC decode contract mismatch");
    }
    // 五只手应拆成 4 + 1，逐个核对裁剪次序与原图像素。
    cv::Mat image(
        640,
        360,
        CV_8UC3
    );
    cv::randu(
        image,
        0,
        256
    );
    const auto original = image.clone();
    std::vector<rtmpose::Region> regions;
    for (int i = 0; i < 5; ++i) {
        const double left = 50.0 * i;
        regions.push_back(rtmpose::makeRegion({left, 10, left + 80, 100}));
    }
    for (std::size_t start : {0, 4}) {
        const auto batch = rtmpose::prepareBatch(
            image,
            regions,
            start
        );
        const std::size_t expected = start == 0 ? 4 : 1;
        if (batch.regions.size() != expected || batch.tensor.size() != expected * 3 * 256 * 256) {
            throw std::runtime_error("Pose batch shape mismatch");
        }
        for (std::size_t i = 0; i < expected; ++i) {
            const auto crop = rtmpose::preprocess(
                original,
                regions[start + i]
            );
            if (batch.regions[i].bbox != regions[start + i].bbox || !std::equal(
                crop.begin(),
                crop.end(),
                batch.tensor.begin() + i * crop.size()
            )) {
                throw std::runtime_error("Pose batch order mismatch");
            }
        }
    }
    const auto delta = cv::norm(
        image,
        original,
        cv::NORM_INF
    );
    if (delta != 0) {
        throw std::runtime_error("Shared image was modified");
    }
    bool rejected = false;
    try {
        rtmpose::makeRegion({10, 10, 5, 20});
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    if (!rejected) {
        throw std::runtime_error("Invalid ROI accepted");
    }
    std::cout << "PASS: ROI and SimCC boundary cases\n";
}
