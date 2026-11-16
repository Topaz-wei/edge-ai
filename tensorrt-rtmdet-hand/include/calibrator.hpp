// RTMDet专用EntropyCalibrator2：只消费审计清单中的整图FP32张量，不重复预处理。
#pragma once
#include <NvInfer.h>
#include <exception>
#include <filesystem>
#include <string>
#include <vector>

namespace rtmdet {
struct CalibrationSample {
    std::filesystem::path path;
    std::string sha256;
};
std::string fileHash(const std::filesystem::path& path);
std::vector<CalibrationSample> auditCalibration(const std::filesystem::path& manifest);

class DetectorCalibrator : public nvinfer1::IInt8EntropyCalibrator2 {
public:
    explicit DetectorCalibrator(std::vector<CalibrationSample> samples);
    ~DetectorCalibrator() override;
    int getBatchSize() const noexcept override;
    bool getBatch(
        void* bindings[],
        const char* names[],
        int count
    ) noexcept override;
    const void* readCalibrationCache(std::size_t& length) noexcept override;
    void writeCalibrationCache(
        const void* data,
        std::size_t length
    ) noexcept override;
    void verifyAndSave(const std::filesystem::path& path) const;
    std::size_t consumed() const { return next_; }
private:
    std::vector<CalibrationSample> samples_;
    void* device_ = nullptr;
    std::size_t next_ = 0;
    std::vector<char> cache_;
    std::exception_ptr failure_;
};
}
