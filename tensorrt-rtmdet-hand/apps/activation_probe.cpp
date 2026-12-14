// RTMDet独立诊断入口：通过公共 C++ builder 构建增加中间输出的 ONNX，并按样本保存具名激活。
// 不改变冻结 runtime 或模型预处理；原始二进制为 FP32，形状由探针配置记录。
#include "edge/trt/builder.hpp"
#include "edge/trt/runner.hpp"
#include "calibrator.hpp"
#include "edge/trt/tensor_io.hpp"
#include <cmath>
#include <memory>
#include <opencv2/core.hpp>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

class ProbeLogger : public nvinfer1::ILogger {
public:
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
        if (argc != 5) {
            throw std::runtime_error("Usage: rtmdet_probe build-fp32|build-fp16|build-int8|run config.json engine output_dir");
        }
        const std::string action(argv[1]);
        cv::FileStorage config(
            argv[2],
            cv::FileStorage::READ
        );
        if (!config.isOpened()) {
            throw std::runtime_error("Cannot read probe config");
        }
        if (action == "build-fp32" || action == "build-fp16" || action == "build-int8") {
            edge::trt::BuildOptions options;
            options.onnxPath = static_cast<std::string>(config["onnx"]);
            options.enginePath = argv[3];
            options.precision = action == "build-fp32" ? edge::trt::Precision::FP32 :
                (action == "build-fp16" ? edge::trt::Precision::FP16 : edge::trt::Precision::INT8);
            const std::string cache = std::string(argv[3]) + ".cache";
            if (std::filesystem::exists(cache)) {
                throw std::runtime_error("Refusing to overwrite diagnostic cache");
            }
            std::unique_ptr<rtmdet::DetectorCalibrator> calibrator;
            if (action == "build-int8") {
                const std::string audit = config["audit"];
                cv::FileStorage auditConfig(audit, cv::FileStorage::READ);
                if (rtmdet::fileHash(options.onnxPath) != static_cast<std::string>(auditConfig["onnx_sha256"])) {
                    throw std::runtime_error("Probe model identity mismatch");
                }
                calibrator = std::make_unique<rtmdet::DetectorCalibrator>(rtmdet::auditCalibration(audit));
                options.calibrator = calibrator.get();
                options.int8Fp16Fallback = true;
            }
            options.workspaceBytes = 2ULL * 1024 * 1024 * 1024;
            options.tf32 = false;
            options.inputs = {{"input", {1, 3, 320, 320}, {1, 3, 320, 320}, {1, 3, 320, 320}, {1, 3, 320, 320}, {1, 3, 320, 320}}};
            for (const auto& node : config["outputs"]) {
                edge::trt::BuildOutput output;
                output.name = static_cast<std::string>(node["name"]);
                node["shape"] >> output.shape;
                options.outputs.push_back(output);
            }
            ProbeLogger logger;
            edge::trt::buildEngine(
                options,
                logger
            );
            if (calibrator) {
                calibrator->verifyAndSave(cache);
                std::cout << "Fresh calibration consumed " << calibrator->consumed() << " tensors\n";
            }
            const auto bytes = edge::trt::loadEngineFile(argv[3]);
            std::unique_ptr<nvinfer1::IRuntime> runtime(nvinfer1::createInferRuntime(logger));
            if (!runtime) {
                throw std::runtime_error("Cannot create inspector runtime");
            }
            std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(bytes.data(), bytes.size()));
            if (!engine) {
                throw std::runtime_error("Cannot reload diagnostic engine");
            }
            std::unique_ptr<nvinfer1::IEngineInspector> inspector(engine->createEngineInspector());
            if (!inspector) {
                throw std::runtime_error("Cannot create inspector");
            }
            std::ofstream layerFile(std::string(argv[3]) + ".layers.json");
            layerFile << inspector->getEngineInformation(nvinfer1::LayerInformationFormat::kJSON);
            layerFile.close();
            if (!layerFile) {
                throw std::runtime_error("Cannot write inspector");
            }
            std::cout << "Probe engine saved: " << argv[3] << '\n';
            return 0;
        }
        if (action != "run") {
            throw std::runtime_error("Unknown action");
        }
        const std::filesystem::path folder(argv[4]);
        if (std::filesystem::exists(folder)) {
            throw std::runtime_error("Refusing to overwrite probe outputs");
        }
        std::filesystem::create_directories(folder);
        edge::trt::Runner runner(argv[3]);
        runner.setInputShape({4, {1, 3, 320, 320}});
        std::size_t count = 0;
        for (const auto& sample : config["samples"]) {
            const auto input = edge::trt::loadFloatFile(static_cast<std::string>(sample["tensor"]));
            if (input.size() != 3 * 320 * 320) {
                throw std::runtime_error("Probe input size mismatch");
            }
            for (const float value : input) {
                if (!std::isfinite(value)) {
                    throw std::runtime_error("Nonfinite probe input");
                }
            }
            const auto result = runner.inferNamed(input);
            if (result.size() != config["outputs"].size()) {
                throw std::runtime_error("Probe output count mismatch");
            }
            for (const auto& output : config["outputs"]) {
                const std::string name = output["name"];
                std::vector<int> shape;
                output["shape"] >> shape;
                const auto& info = runner.tensorInfo(name);
                if (info.shape.nbDims != static_cast<int>(shape.size())) {
                    throw std::runtime_error("Probe rank mismatch");
                }
                for (std::size_t index = 0; index < shape.size(); ++index) {
                    if (info.shape.d[index] != (shape[index] == -1 ? 1 : shape[index])) {
                        throw std::runtime_error("Probe shape mismatch");
                    }
                }
                const std::string filename = static_cast<std::string>(sample["id"]) + "_" + static_cast<std::string>(output["file"]) + ".bin";
                std::ofstream stream(
                    folder / filename,
                    std::ios::binary
                );
                const auto& values = result.at(name);
                for (const float value : values) {
                    if (!std::isfinite(value)) {
                        throw std::runtime_error("Nonfinite activation: " + name);
                    }
                }
                stream.write(
                    reinterpret_cast<const char*>(values.data()),
                    values.size() * sizeof(float)
                );
                stream.close();
                if (!stream) {
                    throw std::runtime_error("Cannot save activation");
                }
            }
            ++count;
        }
        std::ofstream complete(folder / "complete.txt");
        complete << count << '\n';
        complete.close();
        if (!complete) {
            throw std::runtime_error("Cannot save completion marker");
        }
        std::cout << "Saved " << count << " samples\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
