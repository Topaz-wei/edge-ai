// 360×640 BGR 整图只上传一次。半尺寸采样、右下填充与贪心 NMS 保持参考路径的顺序和阈值。
#include "cuda_detector.hpp"
#include "reference.hpp"
#include "edge/trt/tensor_io.hpp"
#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>
#include <cstring>
#include <stdexcept>

namespace rtmdet {
namespace {
using edge::trt::checkCuda;
constexpr int width = 360;
constexpr int height = 640;
constexpr int bytes = width * height * 3;
constexpr int side = 320;
constexpr int anchors = 2100;
constexpr int limit = 100;
constexpr int threads = 256;
struct Output {
    float4 boxes[limit];
    float scores[limit];
    int count;
};

__global__ void resizeBgr(
    const unsigned char* image,
    const float* table,
    float* tensor
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int x = (i % side) * 2;
    const int y = (i / side) * 2;
    for (int c = 0; c < 3; ++c) {
        int value = 114;
        if (x < width) {
            const auto* p = image + (y * width + x) * 3 + c;
            // OpenCV 在精确缩小一半时使用四像素平均，先舍入到 uint8。
            value = (p[0] + p[3] + p[3 * width] + p[3 * width + 3] + 2) >> 2;
        }
        tensor[c * side * side + i] = table[c * 256 + value];
    }
}

__device__ float area(float4 box) {
    const float w = fmaxf(
        0.f,
        box.z - box.x
    );
    const float h = fmaxf(
        0.f,
        box.w - box.y
    );
    return w * h;
}

__device__ bool suppressed(
    float4 a,
    float4 b
) {
    const float right = fminf(
        a.z,
        b.z
    );
    const float left = fmaxf(
        a.x,
        b.x
    );
    const float bottom = fminf(
        a.w,
        b.w
    );
    const float top = fmaxf(
        a.y,
        b.y
    );
    const float w = fmaxf(
        0.f,
        right - left
    );
    const float h = fmaxf(
        0.f,
        bottom - top
    );
    const float intersection = w * h;
    const float areaA = area(a);
    const float areaB = area(b);
    const float denominator = fmaxf(
        areaA + areaB - intersection,
        1e-30f
    );
    return intersection / denominator > 0.6f;
}

// 分数低于最终阈值的框不可能抑制高分框。每轮并行找最高分并抑制，其余同分按原索引排序。
__global__ void selectHands(
    const float4* boxes,
    const float* scores,
    Output* output
) {
    __shared__ float active[anchors + 1];
    __shared__ int winners[threads];
    __shared__ int invalid;
    const int lane = threadIdx.x;
    if (lane == 0) {
        invalid = 0;
        active[anchors] = 0.3f;
        output->count = 0;
    }
    __syncthreads();
    for (int i = lane; i < anchors; i += threads) {
        const auto b = boxes[i];
        if (!isfinite(scores[i]) || !isfinite(b.x) || !isfinite(b.y) || !isfinite(b.z) || !isfinite(b.w)) {
            atomicExch(
                &invalid,
                1
            );
        }
        active[i] = scores[i] > 0.3f ? scores[i] : 0.f;
    }
    __syncthreads();
    if (invalid) {
        if (lane == 0) {
            output->count = -1;
        }
        return;
    }
    for (int rank = 0; rank < limit; ++rank) {
        int best = anchors;
        for (int i = lane; i < anchors; i += threads) {
            if (active[i] > active[best]) {
                best = i;
            }
        }
        winners[lane] = best;
        __syncthreads();
        for (int stride = threads / 2; stride; stride /= 2) {
            if (lane < stride) {
                const int other = winners[lane + stride];
                if (active[other] > active[best] || (active[other] == active[best] && other < best)) {
                    best = other;
                    winners[lane] = best;
                }
            }
            __syncthreads();
        }
        const int index = winners[0];
        if (index == anchors) {
            return;
        }
        const float4 b = boxes[index];
        if (lane == 0) {
            // 先按原始框做 NMS，再按 cv::Rect2f 的 x + width 顺序求交。空框也占原始排名。
            const float x = fmaxf(
                0.f,
                b.x * 2
            );
            const float y = fmaxf(
                0.f,
                b.y * 2
            );
            const float w = fminf(
                width,
                b.x * 2 + (b.z - b.x) * 2
            ) - x;
            const float h = fminf(
                height,
                b.y * 2 + (b.w - b.y) * 2
            ) - y;
            if (w > 0 && h > 0) {
                const int slot = output->count++;
                output->boxes[slot] = {x, y, w, h};
                output->scores[slot] = scores[index];
            }
        }
        __syncthreads();
        for (int i = lane; i < anchors; i += threads) {
            if (i == index || (active[i] > 0 && suppressed(
                    boxes[i],
                    b
                ))) {
                active[i] = 0;
            }
        }
        __syncthreads();
    }
}

template<class T>
void download(
    T* target,
    const void* source,
    std::size_t count,
    cudaStream_t stream
) {
    checkCuda(
        cudaMemcpyAsync(
            target,
            source,
            count * sizeof(T),
            cudaMemcpyDeviceToHost,
            stream
        ),
        "download RTMDet results"
    );
}
}

struct CudaDetector::Storage {
    unsigned char image[bytes];
    float table[3 * 256];
    Output output;
};

struct CudaDetector::Results {
    Output compact;
    float coordinates[anchors * 4];
    float confidence[anchors];
};

CudaDetector::CudaDetector(
    edge::trt::Runner& runner,
    bool pinned
) : results_(edge::trt::makeResultBuffer<Results>(pinned)), runner_(runner) {
    if (runner.inputElements() != 3 * side * side ||
        runner.tensorInfo("1442").activeBytes != anchors * sizeof(float4) ||
        runner.tensorInfo("1415").activeBytes != anchors * sizeof(float)) {
        throw std::runtime_error("Unexpected RTMDet shape");
    }
    const double mean[]{103.53, 116.28, 123.675};
    const double sigma[]{57.375, 57.12, 58.395};
    float table[3 * 256];
    for (int c = 0; c < 3; ++c) {
        for (int i = 0; i < 256; ++i) {
            table[c * 256 + i] = static_cast<float>((i - mean[c]) / sigma[c]);
        }
    }
    try {
        checkCuda(
            cudaEventCreateWithFlags(
                &ready_,
                cudaEventDisableTiming
            ),
            "create BGR event"
        );
        checkCuda(
            cudaMallocHost(
                &staging_,
                bytes
            ),
            "allocate BGR staging"
        );
        checkCuda(
            cudaMalloc(
                &device_,
                sizeof(Storage)
            ),
            "allocate RTMDet scratch"
        );
        checkCuda(
            cudaMemcpy(
                device_->table,
                table,
                sizeof(table),
                cudaMemcpyHostToDevice
            ),
            "upload BGR normalization"
        );
    } catch (...) {
        if (ready_) {
            cudaEventDestroy(ready_);
        }
        cudaFreeHost(staging_);
        cudaFree(device_);
        throw;
    }
}

CudaDetector::~CudaDetector() {
    cudaStreamSynchronize(runner_.stream());
    cudaEventDestroy(ready_);
    cudaFreeHost(staging_);
    cudaFree(device_);
}

const unsigned char* CudaDetector::image() const {
    return device_->image;
}

const float4* CudaDetector::boxes() const {
    return device_->output.boxes;
}

void CudaDetector::upload(const cv::Mat& image) {
    if (image.type() != CV_8UC3 || image.cols != width || image.rows != height) {
        throw std::runtime_error("Expected 360x640 BGR image");
    }
    for (int y = 0; y < height; ++y) {
        std::memcpy(
            staging_ + y * width * 3,
            image.ptr(y),
            width * 3
        );
    }
    checkCuda(
        cudaMemcpyAsync(
            device_->image,
            staging_,
            bytes,
            cudaMemcpyHostToDevice,
            runner_.stream()
        ),
        "upload shared BGR"
    );
    checkCuda(
        cudaEventRecord(
            ready_,
            runner_.stream()
        ),
        "publish shared BGR"
    );
}

void CudaDetector::prepare() {
    resizeBgr<<<side * side / threads, threads, 0, runner_.stream()>>>(
        image(),
        device_->table,
        runner_.deviceInput()
    );
    checkCuda(
        cudaGetLastError(),
        "RTMDet resize"
    );
}

std::vector<Hand> CudaDetector::finish(bool gpuNms) {
    const auto* raw = static_cast<const float4*>(runner_.deviceTensor("1442"));
    const auto* scores = static_cast<const float*>(runner_.deviceTensor("1415"));
    const auto stream = runner_.stream();
    std::vector<Hand> result;
    if (gpuNms) {
        selectHands<<<1, threads, 0, stream>>>(
            raw,
            scores,
            &device_->output
        );
        checkCuda(
            cudaGetLastError(),
            "RTMDet NMS"
        );
        auto& host = results_->compact;
        download(
            &host,
            &device_->output,
            1,
            stream
        );
        checkCuda(
            cudaStreamSynchronize(stream),
            "wait for RTMDet NMS"
        );
        if (host.count < 0 || host.count > limit) {
            throw std::runtime_error("Invalid RTMDet output");
        }
        for (int i = 0; i < host.count; ++i) {
            const auto b = host.boxes[i];
            result.push_back({{b.x, b.y, b.z, b.w}, host.scores[i]});
        }
        return result;
    }
    download(
        results_->coordinates,
        raw,
        anchors * 4,
        stream
    );
    download(
        results_->confidence,
        scores,
        anchors,
        stream
    );
    checkCuda(
        cudaStreamSynchronize(stream),
        "wait for RTMDet outputs"
    );
    nvtxMarkA("CPU NMS begin");
    const auto selected = postprocess(
        results_->coordinates,
        results_->confidence,
        anchors,
        0.5
    );
    nvtxMarkA("CPU NMS end");
    const cv::Rect2f bounds{0, 0, width, height};
    for (const auto& b : selected) {
        const cv::Rect2f box{float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])};
        const auto clipped = box & bounds;
        if (!clipped.empty()) {
            result.push_back({clipped, float(b[4])});
        }
    }
    return result;
}
}
