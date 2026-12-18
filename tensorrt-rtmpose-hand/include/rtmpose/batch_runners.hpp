// 管理 RTMPose 动态单实例与按批次固定的执行实例。所有实例串行复用同一条流。
#pragma once
#include "edge/trt/runner.hpp"
#include "edge/trt/tensor_io.hpp"
#include "rtmpose/video_batch.hpp"
#include <array>
#include <iostream>

namespace rtmpose {
class BatchRunners {
    using Runner = edge::trt::Runner;

public:
    // 首个实例在独立测试中可自建流；视频模式下借用检测器的流。
    BatchRunners(
        const std::string& path,
        cudaStream_t stream,
        bool fixed,
        bool graph
    ) {
        runners_[0] = std::make_unique<Runner>(
            path,
            0,
            stream
        );
        auto& first = *runners_[0];
        setBatch(
            first,
            maxBatch
        );
        setBatch(
            first,
            1
        );
        if (!fixed && !graph) {
            return;
        }
        try {
            for (std::size_t i = 0; i < maxBatch; ++i) {
                if (i != 0) {
                    runners_[i] = std::make_unique<Runner>(
                        path,
                        0,
                        first.stream()
                    );
                    setBatch(
                        *runners_[i],
                        i + 1
                    );
                }
                if (graph) {
                    runners_[i]->prepareGraph();
                } else {
                    warmup(*runners_[i]);
                }
            }
            fixed_ = true;
            graph_ = graph;
        } catch (const std::exception& error) {
            std::cerr << (graph ? "RTMPose Graph fallback: " : "RTMPose fixed fallback: ")
                      << error.what() << '\n';
            for (std::size_t i = 1; i < maxBatch; ++i) {
                runners_[i].reset();
            }
            // 清理可能已捕获的首批图，整组退回单实例动态模式。
            setBatch(
                first,
                1
            );
        }
    }

    bool fixed() const { return fixed_; }
    bool graph() const { return graph_; }

    std::size_t ioBytes() const {
        std::size_t bytes = 0;
        for (const auto& runner : runners_) {
            if (runner) {
                for (const auto& tensor : runner->tensors()) {
                    bytes += tensor.capacityBytes;
                }
            }
        }
        return bytes;
    }

    Runner& select(std::size_t count) {
        if (count == 0 || count > maxBatch) {
            throw std::out_of_range("Invalid RTMPose batch");
        }
        if (fixed_) {
            return *runners_[count - 1];
        }
        auto& runner = *runners_[0];
        if (count != active_) {
            setBatch(
                runner,
                count
            );
            active_ = count;
        }
        return runner;
    }

private:
    static void setBatch(
        Runner& runner,
        std::size_t count
    ) {
        const auto n = static_cast<int>(count);
        runner.setInputShape(nvinfer1::Dims4{n, 3, 256, 256});
        for (const auto* name : {"simcc_x", "simcc_y"}) {
            const auto shape = runner.tensorInfo(name).shape;
            if (shape.nbDims != 3 || shape.d[0] != n || shape.d[1] != 21 || shape.d[2] != 512) {
                throw std::runtime_error("Unexpected RTMPose output shape");
            }
        }
    }

    // 将各形状的首次提交放在启动阶段。只使用普通 enqueue，不创建 Graph。
    static void warmup(Runner& runner) {
        edge::trt::checkCuda(
            cudaMemsetAsync(
                runner.deviceInput(),
                0,
                runner.inputInfo().activeBytes,
                runner.stream()
            ),
            "zero RTMPose input"
        );
        runner.enqueueDevice();
        edge::trt::checkCuda(
            cudaStreamSynchronize(runner.stream()),
            "warm up RTMPose batch"
        );
    }

    // 数组逆序析构，独立运行时作为流所有者的首个 Runner 最后释放。
    std::array<std::unique_ptr<Runner>, maxBatch> runners_;
    std::size_t active_ = 1;
    bool fixed_ = false;
    bool graph_ = false;
};
}
