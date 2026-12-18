// 同一手部流上的仿射采样、RGB 归一化和 SimCC 解码。保持 CPU 参考的取整与并列峰值规则。
#include "rtmpose/cuda_pose.hpp"
#include "edge/trt/tensor_io.hpp"
#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>
#include <opencv2/imgproc.hpp>
#include <cmath>
#include <stdexcept>

namespace rtmpose {
namespace {
using edge::trt::checkCuda;
constexpr int width = 360;
constexpr int height = 640;
constexpr int side = 256;
constexpr int plane = side * side;
constexpr int bins = 512;
constexpr int blockSize = 256;

struct Affine {
    double a, b, c, d, e, f;
};
struct Transforms {
    Affine values[maxBatch];
};
struct Peak {
    float value;
    int index;
};

// 沿用冻结版本量化到 float 的三个控制点，反算目标像素到业务图的变换。
Affine inverse(const Region& region) {
    const auto center = cv::Point2f(region.center);
    const cv::Point2f top{
        center.x,
        static_cast<float>(region.center.y - region.scale / 2)
    };
    const auto direction = center - top;
    const cv::Point2f source[]{center, top, top + cv::Point2f{-direction.y, direction.x}};
    const cv::Point2f target[]{{128, 128}, {128, 0}, {0, 0}};
    const auto matrix = cv::getAffineTransform(
        source,
        target
    );
    cv::Mat inv;
    cv::invertAffineTransform(
        matrix,
        inv
    );
    const double* m = inv.ptr<double>();
    return {m[0], m[1], m[2], m[3], m[4], m[5]};
}

// 与 Jetson 上 OpenCV 的 getAffineTransform + invertAffineTransform 对齐。
// 直接使用半径/128 会在定点采样的半整数边界改变舍入，需保留主元选择和运算顺序。
// 保留交错的 x、y 方程。拆成两个三阶系统会改变同值主元的选择。
__device__ Affine solveAffine(
    double x,
    double y,
    double top,
    double left
) {
    double rows[6][7]{
        {x, y, 1, 0, 0, 0, 128},
        {0, 0, 0, x, y, 1, 128},
        {x, top, 1, 0, 0, 0, 128},
        {0, 0, 0, x, top, 1, 0},
        {left, top, 1, 0, 0, 0, 0},
        {0, 0, 0, left, top, 1, 0}
    };
    for (int i = 0; i < 6; ++i) {
        int pivot = i;
        for (int j = i + 1; j < 6; ++j) {
            if (fabs(rows[j][i]) > fabs(rows[pivot][i])) {
                pivot = j;
            }
        }
        if (fabs(rows[pivot][i]) < 2.220446049250313e-14) {
            return {};
        }
        for (int k = i; k < 7; ++k) {
            const double temp = rows[i][k];
            rows[i][k] = rows[pivot][k];
            rows[pivot][k] = temp;
        }
        const double reciprocal = -1.0 / rows[i][i];
        for (int j = i + 1; j < 6; ++j) {
            const double scale = rows[j][i] * reciprocal;
            for (int k = i + 1; k < 7; ++k) {
                rows[j][k] = __fma_rn(
                    scale,
                    rows[i][k],
                    rows[j][k]
                );
            }
        }
    }
    double m[6];
    for (int i = 5; i >= 0; --i) {
        double value = rows[i][6];
        for (int j = i + 1; j < 6; ++j) {
            value = __fma_rn(
                -rows[i][j],
                m[j],
                value
            );
        }
        m[i] = value / rows[i][i];
    }
    const double determinant = m[0] * m[4] - m[1] * m[3];
    const double inv = determinant == 0 ? 0 : 1.0 / determinant;
    const double a = m[4] * inv;
    const double b = -m[1] * inv;
    const double d = -m[3] * inv;
    const double e = m[0] * inv;
    return {
        a, b, -a * m[2] - b * m[5],
        d, e, -d * m[2] - e * m[5]
    };
}

// 无旋转方形 ROI。沿用 OpenCV 的 float 控制点，目标中心为 (128,128)。
__global__ void buildTransforms(
    const float4* boxes,
    Transforms* transforms
) {
    const int i = threadIdx.x;
    const auto b = boxes[i];
    const double right = b.x + b.z;
    const double bottom = b.y + b.w;
    const double centerX = (b.x + right) / 2;
    const double centerY = (b.y + bottom) / 2;
    const double radius = 0.625 * fmax(
        right - b.x,
        bottom - b.y
    );
    const float x = static_cast<float>(centerX);
    const float y = static_cast<float>(centerY);
    const float top = static_cast<float>(centerY - radius);
    const float left = x - (y - top);
    transforms->values[i] = solveAffine(
        x,
        y,
        top,
        left
    );
}

__device__ int pixel(
    const unsigned char* image,
    int x,
    int y,
    int channel
) {
    if (x < 0 || x >= width || y < 0 || y >= height) {
        return 0;
    }
    return image[(y * width + x) * 3 + 2 - channel];
}

// OpenCV INTER_LINEAR 将仿射项分别舍入到 10 位定点，再取 5 位插值相位。
__device__ int coordinate(
    double column,
    double row,
    double offset,
    int x,
    int y
) {
    const int horizontal = __double2int_rn(column * x * 1024);
    const int vertical = __double2int_rn((row * y + offset) * 1024);
    return (horizontal + vertical + 16) >> 5;
}

__global__ void sample(
    const unsigned char* image,
    const float* normalization,
    Transforms transforms,
    const Transforms* deviceTransforms,
    float* output
) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int hand = blockIdx.y;
    const auto& m = deviceTransforms ? deviceTransforms->values[hand] : transforms.values[hand];
    const int u = coordinate(
        m.a,
        m.b,
        m.c,
        index % side,
        index / side
    );
    const int v = coordinate(
        m.d,
        m.e,
        m.f,
        index % side,
        index / side
    );
    const int x = u >> 5;
    const int y = v >> 5;
    const int dx = u & 31;
    const int dy = v & 31;
    for (int c = 0; c < 3; ++c) {
        const int p00 = pixel(
            image,
            x,
            y,
            c
        );
        const int p10 = pixel(
            image,
            x + 1,
            y,
            c
        );
        const int p01 = pixel(
            image,
            x,
            y + 1,
            c
        );
        const int p11 = pixel(
            image,
            x + 1,
            y + 1,
            c
        );
        const int upper = (32 - dx) * p00 + dx * p10;
        const int lower = (32 - dx) * p01 + dx * p11;
        const int value = ((32 - dy) * upper + dy * lower + 512) >> 10;
        output[(hand * 3 + c) * plane + index] = normalization[c * 256 + value];
    }
}

// 非有限值必须传到主机报错。分数相同保留索引更小的峰值。
__device__ Peak best(
    Peak left,
    Peak right
) {
    if (!isfinite(left.value)) {
        return left;
    }
    if (!isfinite(right.value) || right.value > left.value ||
        (right.value == left.value && right.index < left.index)) {
        return right;
    }
    return left;
}

__global__ void findPeaks(
    const float* x,
    const float* y,
    Peak* output
) {
    __shared__ Peak candidates[blockSize];
    const int lane = threadIdx.x;
    const int point = blockIdx.x / 2;
    const float* row = ((blockIdx.x & 1) ? y : x) + point * bins;
    candidates[lane] = best(
        {row[lane], lane},
        {row[lane + blockSize], lane + blockSize}
    );
    for (int stride = blockSize / 2; stride > 0; stride /= 2) {
        __syncthreads();
        if (lane < stride) {
            candidates[lane] = best(
                candidates[lane],
                candidates[lane + stride]
            );
        }
    }
    if (lane == 0) {
        output[blockIdx.x] = candidates[0];
    }
}
}

struct CudaPose::Storage {
    unsigned char image[width * height * 3];
    float normalization[3 * 256];
    Peak peaks[maxBatch * joints * 2];
    Transforms transforms;
};

struct CudaPose::Results {
    Peak peaks[2 * maxBatch * joints];
};

CudaPose::CudaPose(
    cudaStream_t stream,
    bool pinned
) : results_(edge::trt::makeResultBuffer<Results>(pinned)), stream_(stream) {
    const double mean[]{123.675, 116.28, 103.53};
    const double deviation[]{58.395, 57.12, 57.375};
    float table[3 * 256];
    for (int c = 0; c < 3; ++c) {
        for (int value = 0; value < 256; ++value) {
            table[c * 256 + value] = static_cast<float>((value - mean[c]) / deviation[c]);
        }
    }
    checkCuda(
        cudaMalloc(
            &device_,
            sizeof(Storage)
        ),
        "allocate pose scratch"
    );
    try {
        checkCuda(
            cudaMemcpy(
                device_->normalization,
                table,
                sizeof(table),
                cudaMemcpyHostToDevice
            ),
            "upload normalization"
        );
    } catch (...) {
        cudaFree(device_);
        throw;
    }
}

CudaPose::~CudaPose() {
    cudaStreamSynchronize(stream_);
    cudaFree(device_);
}

void CudaPose::upload(const cv::Mat& image) {
    if (image.type() != CV_8UC3 || image.cols != width || image.rows != height) {
        throw std::runtime_error("Expected 360x640 BGR image");
    }
    checkCuda(
        cudaMemcpy2DAsync(
            device_->image,
            width * 3,
            image.data,
            image.step[0],
            width * 3,
            height,
            cudaMemcpyHostToDevice,
            stream_
        ),
        "upload pose source"
    );
}

void CudaPose::prepare(
    edge::trt::Runner& runner,
    const std::vector<Region>& regions,
    const unsigned char* sharedImage,
    const float4* deviceBoxes
) {
    if (runner.stream() != stream_ || regions.empty() || regions.size() > maxBatch ||
        runner.inputElements() != regions.size() * 3 * plane) {
        throw std::runtime_error("Invalid CUDA pose batch");
    }
    Transforms transforms{};
    if (deviceBoxes) {
        buildTransforms<<<1, regions.size(), 0, stream_>>>(
            deviceBoxes,
            &device_->transforms
        );
        checkCuda(
            cudaGetLastError(),
            "CUDA ROI parameters"
        );
    } else {
        nvtxMarkA("CPU affine begin");
        for (std::size_t i = 0; i < regions.size(); ++i) {
            transforms.values[i] = inverse(regions[i]);
        }
        nvtxMarkA("CPU affine end");
    }
    const dim3 grid{
        plane / blockSize,
        static_cast<unsigned>(regions.size())
    };
    sample<<<grid, blockSize, 0, stream_>>>(
        sharedImage ? sharedImage : device_->image,
        device_->normalization,
        transforms,
        deviceBoxes ? &device_->transforms : nullptr,
        runner.deviceInput()
    );
    checkCuda(
        cudaGetLastError(),
        "CUDA pose preprocessing"
    );
}

std::vector<double> CudaPose::decode(
    edge::trt::Runner& runner,
    const std::vector<Region>& regions
) {
    const auto count = regions.size() * joints;
    if (runner.stream() != stream_ || regions.empty() || regions.size() > maxBatch ||
        runner.tensorInfo("simcc_x").activeBytes != count * bins * sizeof(float) ||
        runner.tensorInfo("simcc_y").activeBytes != count * bins * sizeof(float)) {
        throw std::runtime_error("Invalid CUDA SimCC shape");
    }
    findPeaks<<<2 * count, blockSize, 0, stream_>>>(
        static_cast<const float*>(runner.deviceTensor("simcc_x")),
        static_cast<const float*>(runner.deviceTensor("simcc_y")),
        device_->peaks
    );
    checkCuda(
        cudaGetLastError(),
        "CUDA SimCC peaks"
    );
    auto* peaks = results_->peaks;
    checkCuda(
        cudaMemcpyAsync(
            peaks,
            device_->peaks,
            2 * count * sizeof(Peak),
            cudaMemcpyDeviceToHost,
            stream_
        ),
        "download pose peaks"
    );
    checkCuda(
        cudaStreamSynchronize(stream_),
        "sync pose peaks"
    );
    std::vector<double> decoded;
    decoded.reserve(count * 6);
    for (std::size_t i = 0; i < count; ++i) {
        const auto x = peaks[2 * i];
        const auto y = peaks[2 * i + 1];
        if (!std::isfinite(x.value) || !std::isfinite(y.value)) {
            throw std::runtime_error("Nonfinite SimCC");
        }
        const float score = 0.5F * (x.value + y.value);
        const double u = score > 0 ? x.index / 2.0 : -0.5;
        const double v = score > 0 ? y.index / 2.0 : -0.5;
        const auto& region = regions[i / joints];
        decoded.insert(
            decoded.end(),
            {u, v, u / side * region.scale + region.center.x - region.scale / 2,
             v / side * region.scale + region.center.y - region.scale / 2,
             score, score > 0 ? 1.0 : 0.0}
        );
    }
    return decoded;
}
}
