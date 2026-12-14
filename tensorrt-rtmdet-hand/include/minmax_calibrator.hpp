// MinMax 算法适配器：复用已审计的张量供给和缓存保存，不复用 Entropy 算法选择。
#pragma once
#include "calibrator.hpp"

namespace rtmdet {
class MinMaxCalibrator final : public nvinfer1::IInt8MinMaxCalibrator {
public:
    explicit MinMaxCalibrator(DetectorCalibrator& source) : source_(source) {}
    int getBatchSize() const noexcept override {
        return source_.getBatchSize();
    }
    bool getBatch(
        void* bindings[],
        const char* names[],
        int count
    ) noexcept override {
        return source_.getBatch(
            bindings,
            names,
            count
        );
    }
    const void* readCalibrationCache(std::size_t& length) noexcept override {
        return source_.readCalibrationCache(length);
    }
    void writeCalibrationCache(
        const void* data,
        std::size_t length
    ) noexcept override {
        source_.writeCalibrationCache(
            data,
            length
        );
    }
private:
    DetectorCalibrator& source_;
};
}
