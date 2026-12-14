// RTMDet MinMax 对照构建入口；仅替换算法，原 Entropy 构建入口与资产保持独立。
#include "minmax_calibrator.hpp"
#include "edge/trt/builder.hpp"
#include "edge/trt/tensor_io.hpp"
#include <opencv2/core.hpp>
#include <cuda_runtime_api.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>

class Logger : public nvinfer1::ILogger {
    void log(
        Severity severity,
        const char* message
    ) noexcept override {
        if (severity <= Severity::kINFO) {
            std::cerr << message << '\n';
        }
    }
};

int main(
    int argc,
    char** argv
) {
    try {
        if (argc != 6) {
            throw std::runtime_error("Usage: rtmdet_minmax audit|build audit.json config.json engine cache");
        }
        const std::string action = argv[1];
        if (action != "audit" && action != "build") {
            throw std::runtime_error("Unknown action");
        }
        const auto auditHash = rtmdet::fileHash(argv[2]);
        const auto configHash = rtmdet::fileHash(argv[3]);
        auto samples = rtmdet::auditCalibration(argv[2]);
        cv::FileStorage audit(argv[2], cv::FileStorage::READ);
        const std::string model = audit["onnx_path"];
        const std::string modelHash = audit["onnx_sha256"];
        if (rtmdet::fileHash(model) != modelHash) {
            throw std::runtime_error("Derived model identity mismatch");
        }
        cv::FileStorage config(argv[3], cv::FileStorage::READ);
        std::vector<int> shape;
        std::vector<int> calibrationShape;
        config["inference_shape"] >> shape;
        config["calibration_shape"] >> calibrationShape;
        if (!config.isOpened() || static_cast<std::string>(config["precision"]) != "int8" ||
            static_cast<int>(config["workspace_mib"]) != 2048 || static_cast<int>(config["tf32"]) != 0 ||
            static_cast<int>(config["calibration_count"]) != 285 ||
            static_cast<std::string>(config["calibration_algorithm"]) != "IInt8MinMaxCalibrator" ||
            static_cast<std::string>(config["cache_policy"]) != "fresh_only_no_reuse" ||
            shape != std::vector<int>({1, 3, 320, 320}) || calibrationShape != shape ||
            config["fp16_fallback"].empty()) {
            throw std::runtime_error("Invalid INT8 calibration/build configuration");
        }
        const int fallback = config["fp16_fallback"];
        if (fallback != 0 && fallback != 1) {
            throw std::runtime_error("Invalid FP16 fallback flag");
        }
        if (action == "audit") {
            std::cout << "CPU audit passed: 285 fixed-shape finite tensors and model identity\n";
            return 0;
        }
        const std::filesystem::path enginePath(argv[4]);
        const std::filesystem::path cachePath(argv[5]);
        const auto temporary = enginePath.string() + ".building";
        const auto inspectorPath = enginePath.string() + ".layers.json";
        const auto metaPath = cachePath.string() + ".meta.json";
        if (std::filesystem::exists(enginePath) || std::filesystem::exists(cachePath) ||
            std::filesystem::exists(temporary) || std::filesystem::exists(inspectorPath) || std::filesystem::exists(metaPath)) {
            throw std::runtime_error("INT8 outputs already exist; preserve the prior experiment");
        }
        int cudaVersion = 0;
        edge::trt::checkCuda(cudaRuntimeGetVersion(&cudaVersion), "query CUDA version");
        rtmdet::DetectorCalibrator calibrator(std::move(samples));
        edge::trt::BuildOptions options;
        options.onnxPath = model;
        options.enginePath = temporary;
        options.precision = edge::trt::Precision::INT8;
        options.int8Fp16Fallback = fallback != 0;
        options.tf32 = false;
        options.workspaceBytes = 2ULL * 1024 * 1024 * 1024;
        rtmdet::MinMaxCalibrator minmax(calibrator);
        if (minmax.getAlgorithm() != nvinfer1::CalibrationAlgoType::kMINMAX_CALIBRATION) {
            throw std::runtime_error("Expected MinMax calibration algorithm");
        }
        options.calibrator = &minmax;
        options.inputs = {{"input", shape, shape, shape, shape, calibrationShape}};
        options.outputs = {{"1442", {1, 2100, 4}}, {"1415", {1, 2100, 1}}};
        Logger logger;
        edge::trt::buildEngine(options, logger);
        calibrator.verifyAndSave(cachePath);
        if (rtmdet::fileHash(argv[2]) != auditHash || rtmdet::fileHash(argv[3]) != configHash ||
            rtmdet::fileHash(model) != modelHash) {
            throw std::runtime_error("Build identity changed during calibration");
        }
        const auto bytes = edge::trt::loadEngineFile(temporary);
        std::unique_ptr<nvinfer1::IRuntime> runtime(nvinfer1::createInferRuntime(logger));
        if (!runtime) {
            throw std::runtime_error("Cannot create runtime");
        }
        std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(bytes.data(), bytes.size()));
        if (!engine) {
            throw std::runtime_error("Cannot reload INT8 engine");
        }
        std::unique_ptr<nvinfer1::IEngineInspector> inspector(engine->createEngineInspector());
        std::ofstream layerFile(inspectorPath);
        layerFile << inspector->getEngineInformation(nvinfer1::LayerInformationFormat::kJSON);
        layerFile.close();
        if (!layerFile) {
            throw std::runtime_error("Cannot save inspector");
        }
        cv::FileStorage meta(metaPath, cv::FileStorage::WRITE | cv::FileStorage::FORMAT_JSON);
        if (!meta.isOpened()) {
            throw std::runtime_error("Cannot save cache metadata");
        }
        meta << "cache_sha256" << rtmdet::fileHash(cachePath);
        meta << "audit_sha256" << auditHash;
        meta << "config_sha256" << configHash;
        meta << "onnx_sha256" << modelHash;
        meta << "engine_sha256" << rtmdet::fileHash(temporary);
        meta << "consumed" << static_cast<int>(calibrator.consumed());
        meta << "cache_reused" << 0;
        meta << "calibration_algorithm" << "IInt8MinMaxCalibrator";
        meta << "fp16_fallback" << fallback;
        meta << "cuda_runtime_version" << cudaVersion;
        meta << "tensorrt_version" << (std::to_string(NV_TENSORRT_MAJOR) + "." + std::to_string(NV_TENSORRT_MINOR) + "." + std::to_string(NV_TENSORRT_PATCH));
        meta.release();
        std::filesystem::rename(temporary, enginePath);
        std::cout << "Built INT8 engine; consumed " << calibrator.consumed() << " inputs, cache fresh\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
