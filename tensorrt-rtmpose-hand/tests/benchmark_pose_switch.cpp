// 隔离 RTMPose 的动态批次切换，用固定图和区域反复执行 1、1、2、2。
// 输出逐次主机墙钟微秒，最后的 decode 会等待同一流上此前提交的工作。
#include "rtmpose/cuda_pose.hpp"
#include "rtmpose/batch_runners.hpp"
#include <array>
#include <chrono>
#include <iostream>
#include <stdexcept>

namespace {
using Clock = std::chrono::steady_clock;
struct Sample {
    int batch;
    bool changed;
    double shape;
    double prepare;
    double enqueue;
    double decode;
    double total;
};

double elapsed(
    Clock::time_point start,
    Clock::time_point finish
) {
    return std::chrono::duration<double, std::micro>(finish - start).count();
}
}

int main(
    int argc,
    char** argv
) {
    try {
        const bool fixed = argc == 2 && std::string(argv[1]) == "--fixed";
        if (argc != 1 && !fixed) {
            throw std::runtime_error("Usage: benchmark_pose_switch [--fixed]");
        }
        rtmpose::BatchRunners runners(
            "tensorrt-rtmpose-hand/engines/rtmpose_hand_int8_fp16.engine",
            nullptr,
            fixed,
            false
        );
        if (runners.fixed() != fixed || runners.graph()) {
            throw std::runtime_error("Unexpected RTMPose mode");
        }
        rtmpose::CudaPose pose(runners.select(1).stream());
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
        pose.upload(image);
        const auto first = rtmpose::makeRegion({40, 128, 154, 230});
        const auto second = rtmpose::makeRegion({190, 304, 345, 456});
        const std::vector<rtmpose::Region> inputs[]{{first}, {first, second}};
        std::array<std::vector<double>, 2> expected;
        constexpr int warmup = 80;
        constexpr int measured = 1200;
        std::vector<Sample> samples;
        samples.reserve(warmup + measured);
        int previous = 0;
        for (int i = 0; i < warmup + measured; ++i) {
            const int batch = 1 + (i / 2) % 2;
            const auto& regions = inputs[batch - 1];
            const auto start = Clock::now();
            auto& runner = runners.select(batch);
            const auto shape = Clock::now();
            pose.prepare(
                runner,
                regions
            );
            const auto prepared = Clock::now();
            runner.enqueueDevice();
            const auto submitted = Clock::now();
            const auto result = pose.decode(
                runner,
                regions
            );
            const auto done = Clock::now();
            auto& reference = expected[batch - 1];
            if (reference.empty()) {
                reference = result;
            }
            if (reference != result) {
                throw std::runtime_error("Pose changed on identical input");
            }
            samples.push_back({
                batch,
                batch != previous,
                elapsed(
                    start,
                    shape
                ),
                elapsed(
                    shape,
                    prepared
                ),
                elapsed(
                    prepared,
                    submitted
                ),
                elapsed(
                    submitted,
                    done
                ),
                elapsed(
                    start,
                    done
                )
            });
            previous = batch;
        }
        std::cout << "iteration,warmup,batch,changed,shape_us,prepare_us,enqueue_us,decode_us,total_us\n";
        for (std::size_t i = 0; i < samples.size(); ++i) {
            const auto& s = samples[i];
            std::cout << i << ',' << (i < warmup) << ',' << s.batch << ',' << s.changed << ','
                      << s.shape << ',' << s.prepare << ',' << s.enqueue << ','
                      << s.decode << ',' << s.total << '\n';
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
