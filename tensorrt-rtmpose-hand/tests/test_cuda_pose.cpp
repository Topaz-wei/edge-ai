// 在真实设备缓冲上逐元素对照 CPU 输入，并用合成 SimCC 验证并列峰值和无效点。
#include "rtmpose/cuda_pose.hpp"
#include "edge/trt/tensor_io.hpp"
#include <iostream>
#include <stdexcept>

namespace {
using edge::trt::checkCuda;

void compareBatch(
    edge::trt::Runner& runner,
    rtmpose::CudaPose& cuda,
    const cv::Mat& image,
    const std::vector<rtmpose::Region>& regions
) {
    const int count = static_cast<int>(regions.size());
    runner.setInputShape(nvinfer1::Dims4{count, 3, 256, 256});
    const auto cpu = rtmpose::prepareBatch(
        image,
        regions,
        0
    );
    std::vector<float> actual(cpu.tensor.size());
    cuda.upload(image);
    cuda.prepare(
        runner,
        regions
    );
    checkCuda(
        cudaMemcpyAsync(
            actual.data(),
            runner.deviceInput(),
            actual.size() * sizeof(float),
            cudaMemcpyDeviceToHost,
            runner.stream()
        ),
        "copy pose input"
    );
    checkCuda(
        cudaStreamSynchronize(runner.stream()),
        "wait for pose input"
    );
    std::size_t errors = 0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        if (actual[i] != cpu.tensor[i]) {
            ++errors;
        }
    }
    if (errors) {
        throw std::runtime_error("ROI mismatches: " + std::to_string(errors));
    }

    std::vector<float> x(count * rtmpose::joints * 512);
    auto y = x;
    for (std::size_t i = 512; i < x.size(); i += 512) {
        x[i + 40] = x[i + 300] = 0.75f;
        y[i + 511] = 0.5f;
    }
    for (const auto* name : {"simcc_x", "simcc_y"}) {
        checkCuda(
            cudaMemcpyAsync(
                runner.deviceTensor(name),
                name[6] == 'x' ? x.data() : y.data(),
                x.size() * sizeof(float),
                cudaMemcpyHostToDevice,
                runner.stream()
            ),
            "inject SimCC"
        );
    }
    const auto expected = rtmpose::decode(
        x,
        y,
        regions
    );
    const auto decoded = cuda.decode(
        runner,
        regions
    );
    if (decoded != expected) {
        throw std::runtime_error("SimCC mismatch");
    }
}
}

int main() {
    try {
        edge::trt::Runner runner("tensorrt-rtmpose-hand/engines/rtmpose_hand_int8_fp16.engine");
        rtmpose::CudaPose cuda(runner.stream());
        cv::Mat padded(
            640,
            371,
            CV_8UC3
        );
        cv::randu(
            padded,
            0,
            256
        );
        const auto image = padded(cv::Rect{3, 0, 360, 640});
        const std::array<double, 4> boxes[]{
            {0, 0, 90, 120},
            {284.3, 515.125, 360, 640},
            {100.9, 250.4, 190.1, 476.25},
            {0, 0, 360, 640}
        };
        std::vector<rtmpose::Region> regions;
        for (const auto& box : boxes) {
            regions.push_back(rtmpose::makeRegion(box));
            compareBatch(
                runner,
                cuda,
                image,
                regions
            );
        }
        std::cout << "PASS: CUDA ROI and SimCC batches 1..4\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
