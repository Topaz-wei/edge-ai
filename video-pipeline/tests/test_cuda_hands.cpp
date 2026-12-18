// Jetson 集成测试：逐元素验证共享图、RTMDet 输入、NMS 和设备框驱动的姿态采样。
#include "cuda_detector.hpp"
#include "reference.hpp"
#include "rtmpose/cuda_pose.hpp"
#include "edge/trt/tensor_io.hpp"
#include <opencv2/imgcodecs.hpp>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using edge::trt::Runner;
using edge::trt::checkCuda;

void compareInput(
    Runner& runner,
    const std::vector<float>& expected,
    const std::string& id
) {
    if (runner.inputElements() != expected.size()) {
        throw std::runtime_error("Shape mismatch " + id);
    }
    std::vector<float> actual(expected.size());
    checkCuda(
        cudaMemcpyAsync(
            actual.data(),
            runner.deviceInput(),
            actual.size() * sizeof(float),
            cudaMemcpyDeviceToHost,
            runner.stream()
        ),
        "read tensor"
    );
    checkCuda(
        cudaStreamSynchronize(runner.stream()),
        "wait tensor"
    );
    std::size_t errors = 0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        if (actual[i] != expected[i]) {
            ++errors;
        }
    }
    if (errors) {
        throw std::runtime_error(id + " tensor differences " + std::to_string(errors));
    }
}

std::vector<rtmdet::Hand> compareNms(rtmdet::CudaDetector& detector) {
    const auto expected = detector.finish(false);
    const auto actual = detector.finish(true);
    if (expected.size() != actual.size()) {
        throw std::runtime_error("NMS count mismatch");
    }
    for (std::size_t i = 0; i < actual.size(); ++i) {
        if (actual[i].box != expected[i].box || actual[i].score != expected[i].score) {
            throw std::runtime_error("NMS box or order mismatch");
        }
    }
    return actual;
}

void inject(
    Runner& runner,
    const std::vector<float4>& boxes,
    const std::vector<float>& scores
) {
    for (const auto* name : {"1442", "1415"}) {
        const void* data = std::string(name) == "1442" ?
            static_cast<const void*>(boxes.data()) : static_cast<const void*>(scores.data());
        checkCuda(
            cudaMemcpyAsync(
                runner.deviceTensor(name),
                data,
                runner.tensorInfo(name).activeBytes,
                cudaMemcpyHostToDevice,
                runner.stream()
            ),
            "inject RTMDet output"
        );
    }
}

void checkEdges(
    Runner& runner,
    rtmdet::CudaDetector& detector
) {
    std::vector<float4> boxes(2100);
    std::vector<float> scores(2100);
    // 包含同分、IoU 恰好为 0.6、完全重合、负坐标、空交集及分数边界。
    boxes[0] = {0, 0, 8, 10};
    boxes[1] = {2, 0, 10, 10};
    boxes[2] = boxes[0];
    boxes[3] = {-10, 40, 30, 60};
    boxes[4] = {200, 0, 220, 20};
    boxes[5] = {50, 50, 60, 60};
    boxes[6] = {70, 70, 80, 80};
    std::fill_n(
        scores.begin(),
        5,
        0.8f
    );
    scores[5] = 0.3f;
    scores[6] = 0.05f;
    inject(
        runner,
        boxes,
        scores
    );
    if (compareNms(detector).size() != 3) {
        throw std::runtime_error("NMS boundary failure");
    }
    for (int i = 0; i < 2100; ++i) {
        const float x = i % 40 * 4;
        const float y = i / 40 * 4;
        boxes[i] = {x, y, x + 2, y + 2};
        scores[i] = 0.9f;
    }
    inject(
        runner,
        boxes,
        scores
    );
    if (compareNms(detector).size() != 100) {
        throw std::runtime_error("NMS limit failure");
    }
    scores.back() = std::numeric_limits<float>::quiet_NaN();
    inject(
        runner,
        boxes,
        scores
    );
    try {
        detector.finish(true);
    } catch (const std::runtime_error& error) {
        if (std::string(error.what()) == "Invalid RTMDet output") {
            return;
        }
        throw;
    }
    throw std::runtime_error("NMS accepted NaN");
}

void comparePose(
    Runner& runner,
    rtmpose::CudaPose& pose,
    rtmdet::CudaDetector& detector,
    const std::vector<rtmdet::Hand>& hands,
    const cv::Mat& image,
    const std::string& id
) {
    std::vector<rtmpose::Region> regions;
    for (const auto& hand : hands) {
        const auto& b = hand.box;
        regions.push_back(rtmpose::makeRegion({b.x, b.y, b.br().x, b.br().y}));
    }
    for (std::size_t i = 0; i < hands.size(); i += rtmpose::maxBatch) {
        const auto batch = rtmpose::prepareBatch(
            image,
            regions,
            i
        );
        const int n = static_cast<int>(batch.regions.size());
        runner.setInputShape(nvinfer1::Dims4{n, 3, 256, 256});
        pose.prepare(
            runner,
            batch.regions,
            detector.image(),
            detector.boxes() + i
        );
        compareInput(
            runner,
            batch.tensor,
            "pose " + id
        );
    }
}
}

int main() {
    try {
        Runner det("tensorrt-rtmdet-hand/engines/rtmdet_hand_fp16.engine");
        Runner poseRunner(
            "tensorrt-rtmpose-hand/engines/rtmpose_hand_int8_fp16.engine",
            0,
            det.stream()
        );
        rtmdet::CudaDetector detector(det);
        rtmpose::CudaPose pose(det.stream());
        checkEdges(
            det,
            detector
        );
        std::size_t total = 0;
        cv::Mat padded(
            640,
            372,
            CV_8UC3
        );
        auto image = padded(cv::Rect{3, 0, 360, 640});
        // 多批次沿用同一张非连续来源图。框间留出间隔，覆盖分数坐标、边界与尾批。
        cv::randu(
            image,
            0,
            256
        );
        detector.upload(image);
        std::vector<float4> boxes(2100);
        std::vector<float> scores(2100);
        for (int i = 0; i < 13; ++i) {
            const float x = i % 4 * 45.125f;
            const float y = i / 4 * 80.25f;
            boxes[i] = {x - 0.75f, y, x + 39.125f, y + 60.5f};
            scores[i] = 0.8f;
        }
        inject(
            det,
            boxes,
            scores
        );
        const auto multiple = compareNms(detector);
        if (multiple.size() != 13) {
            throw std::runtime_error("Wrong synthetic hand count");
        }
        comparePose(
            poseRunner,
            pose,
            detector,
            multiple,
            image,
            "multiple batches"
        );
        for (int i = 1; i <= 46; ++i) {
            const auto id = cv::format(
                "DEV%04d",
                i
            );
            cv::imread("tensorrt-rtmdet-hand/datasets/development_set/images/" + id + ".jpg").copyTo(image);
            detector.upload(image);
            detector.prepare();
            compareInput(
                det,
                rtmdet::preprocess(image),
                "det " + id
            );
            det.enqueueDevice();
            const auto hands = compareNms(detector);
            total += hands.size();
            comparePose(
                poseRunner,
                pose,
                detector,
                hands,
                image,
                id
            );
        }
        if (total != 55) {
            throw std::runtime_error("Unexpected development hand count");
        }
        std::cout << "PASS: 46 RTMDet inputs, NMS and 55 pose tensors exact\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
