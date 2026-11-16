// 校准前及每次供给均校验文件；异常跨TensorRT noexcept回调保存，构建后显式传播。
#include "calibrator.hpp"
#include "edge/trt/tensor_io.hpp"
#include <opencv2/core.hpp>
#include <openssl/evp.h>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <set>
#include <sstream>
#include <stdexcept>
#include <cstring>

namespace rtmdet {
namespace {
constexpr std::size_t kElements = 3 * 320 * 320;
std::vector<float> checkedInput(const CalibrationSample& sample) {
    if (std::filesystem::file_size(sample.path) != kElements * sizeof(float) ||
        fileHash(sample.path) != sample.sha256) {
        throw std::runtime_error("Calibration tensor size/hash mismatch: " + sample.path.string());
    }
    auto values = edge::trt::loadFloatFile(sample.path.string());
    for (const auto value : values) {
        if (!std::isfinite(value)) {
            throw std::runtime_error("Nonfinite calibration input");
        }
    }
    return values;
}
}

std::string fileHash(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Cannot hash: " + path.string());
    }
    const std::vector<char> data{std::istreambuf_iterator<char>(file), {}};
    if (file.bad()) {
        throw std::runtime_error("Cannot read hash input");
    }
    unsigned char hash[EVP_MAX_MD_SIZE]{};
    unsigned int length = 0;
    if (EVP_Digest(data.data(), data.size(), hash, &length, EVP_sha256(), nullptr) != 1) {
        throw std::runtime_error("SHA256 failed");
    }
    std::ostringstream output;
    for (unsigned int i = 0; i < length; ++i) {
        output << std::hex << std::setfill('0') << std::setw(2) << static_cast<int>(hash[i]);
    }
    return output.str();
}

std::vector<CalibrationSample> auditCalibration(const std::filesystem::path& manifest) {
    cv::FileStorage data(manifest.string(), cv::FileStorage::READ);
    if (!data.isOpened() || static_cast<int>(data["count"]) != 285 || data["samples"].size() != 285 ||
        static_cast<std::string>(data["dtype"]) != "float32") {
        throw std::runtime_error("Expected exactly 285 FP32 calibration tensors");
    }
    std::vector<int> shape;
    data["shape"] >> shape;
    if (shape != std::vector<int>({1, 3, 320, 320})) {
        throw std::runtime_error("Invalid calibration shape");
    }
    std::vector<CalibrationSample> samples;
    std::set<std::string> paths;
    std::set<std::string> hashes;
    for (const auto& node : data["samples"]) {
        CalibrationSample sample{static_cast<std::string>(node["path"]), static_cast<std::string>(node["sha256"])};
        const std::string id = node["id"];
        const auto canonical = std::filesystem::canonical(sample.path);
        if (id.rfind("CAL", 0) != 0 || canonical.parent_path().filename() != "tensors" ||
            canonical.parent_path().parent_path().filename() != "calibration_set" ||
            canonical.stem() != id || !paths.insert(canonical.string()).second || !hashes.insert(sample.sha256).second) {
            throw std::runtime_error("Invalid or duplicate calibration identity");
        }
        checkedInput(sample);
        samples.push_back(std::move(sample));
    }
    return samples;
}

DetectorCalibrator::DetectorCalibrator(std::vector<CalibrationSample> samples) : samples_(std::move(samples)) {
    edge::trt::checkCuda(cudaMalloc(&device_, kElements * sizeof(float)), "allocate calibration input");
}
DetectorCalibrator::~DetectorCalibrator() {
    if (device_) {
        cudaFree(device_);
    }
}
int DetectorCalibrator::getBatchSize() const noexcept { return 1; }

bool DetectorCalibrator::getBatch(
    void* bindings[],
    const char* names[],
    int count
) noexcept {
    try {
        if (failure_) {
            return false;
        }
        if (count != 1 || !names || !bindings || !names[0] || std::strcmp(names[0], "input") != 0) {
            throw std::runtime_error("Unexpected calibrator binding");
        }
        if (next_ == samples_.size()) {
            return false;
        }
        const auto values = checkedInput(samples_[next_]);
        edge::trt::checkCuda(
            cudaMemcpy(device_, values.data(), values.size() * sizeof(float), cudaMemcpyHostToDevice),
            "copy calibration input"
        );
        bindings[0] = device_;
        ++next_;
        return true;
    } catch (...) {
        failure_ = std::current_exception();
        return false;
    }
}

const void* DetectorCalibrator::readCalibrationCache(std::size_t& length) noexcept {
    // 第一轮强制真实消费全部样本，绝不静默复用其它模型或其它顺序的cache。
    length = 0;
    return nullptr;
}
void DetectorCalibrator::writeCalibrationCache(
    const void* data,
    std::size_t length
) noexcept {
    try {
        if (!data || length == 0) {
            throw std::runtime_error("Empty calibration cache");
        }
        const auto* bytes = static_cast<const char*>(data);
        cache_.assign(bytes, bytes + length);
    } catch (...) {
        failure_ = std::current_exception();
    }
}
void DetectorCalibrator::verifyAndSave(const std::filesystem::path& path) const {
    if (failure_) {
        std::rethrow_exception(failure_);
    }
    if (next_ != 285 || samples_.size() != 285 || cache_.empty() || std::filesystem::exists(path)) {
        throw std::runtime_error("Incomplete calibration or cache already exists");
    }
    std::ofstream file(path, std::ios::binary);
    file.write(cache_.data(), cache_.size());
    file.close();
    if (!file) {
        throw std::runtime_error("Cannot save cache");
    }
}
}
