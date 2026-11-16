// RTMDet离线C++入口：公共Builder构建、公共Runner推理和模型专用预后处理。
#include "reference.hpp"
#include "edge/trt/builder.hpp"
#include "edge/trt/runner.hpp"
#include "edge/trt/tensor_io.hpp"
#include <opencv2/imgcodecs.hpp>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>

class Logger : public nvinfer1::ILogger {
    void log(Severity severity, const char* message) noexcept override {
        if (severity <= Severity::kINFO) {
            std::cerr << message << '\n';
        }
    }
};

int main(int argc, char** argv) {
    try {
        if (argc != 6) {
            throw std::runtime_error("Usage: rtmdet_offline build onnx engine fp32|fp16 inspector.json OR run engine cases.json image|tensor output_dir");
        }
        Logger logger;
        const std::string command = argv[1];
        if (command == "build") {
            const std::string precision = argv[4];
            if (precision != "fp32" && precision != "fp16") {
                throw std::runtime_error("Invalid precision");
            }
            edge::trt::BuildOptions options;
            options.onnxPath = argv[2];
            options.enginePath = argv[3];
            options.precision = precision == "fp16" ? edge::trt::Precision::FP16 : edge::trt::Precision::FP32;
            options.workspaceBytes = 2ULL * 1024 * 1024 * 1024;
            options.tf32 = false;
            options.inputs = {{"input", {1, 3, 320, 320}, {1, 3, 320, 320}, {1, 3, 320, 320}, {1, 3, 320, 320}, {}}};
            options.outputs = {{"1442", {1, 2100, 4}}, {"1415", {1, 2100, 1}}};
            edge::trt::buildEngine(options, logger);
            const auto bytes = edge::trt::loadEngineFile(argv[3]);
            std::unique_ptr<nvinfer1::IRuntime> runtime(nvinfer1::createInferRuntime(logger));
            std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(bytes.data(), bytes.size()));
            if (!engine) {
                throw std::runtime_error("Cannot reload engine");
            }
            std::unique_ptr<nvinfer1::IEngineInspector> inspector(engine->createEngineInspector());
            std::ofstream report(argv[5]);
            report << inspector->getEngineInformation(nvinfer1::LayerInformationFormat::kJSON);
            if (!report) {
                throw std::runtime_error("Cannot write inspector");
            }
        } else if (command == "run") {
            const std::string mode = argv[4];
            if (mode != "image" && mode != "tensor") {
                throw std::runtime_error("Invalid input mode");
            }
            const std::filesystem::path folder(argv[5]);
            if (std::filesystem::exists(folder)) {
                throw std::runtime_error("Output directory already exists");
            }
            std::filesystem::create_directories(folder);
            cv::FileStorage cases(argv[3], cv::FileStorage::READ);
            if (!cases.isOpened()) {
                throw std::runtime_error("Cannot read cases");
            }
            edge::trt::Runner runner(argv[2]);
            if (runner.inputInfo().name != "input" || runner.inputElements() != 3 * 320 * 320 || runner.tensors().size() != 3) {
                throw std::runtime_error("Unexpected engine I/O");
            }
            for (const auto& node : cases["samples"]) {
                const auto id = static_cast<std::string>(node["id"]);
                const auto imagePath = static_cast<std::string>(node["image"]);
                auto input = mode == "image" ? rtmdet::preprocess(cv::imread(imagePath)) :
                    edge::trt::loadFloatFile(static_cast<std::string>(node["tensor"]));
                edge::trt::saveFloatBinary((folder / (id + "_input.bin")).string(), input);
                auto outputs = runner.inferNamed(input);
                const auto& boxes = outputs.at("1442");
                const auto& scores = outputs.at("1415");
                if (boxes.size() != 8400 || scores.size() != 2100) {
                    throw std::runtime_error("Unexpected output shapes");
                }
                edge::trt::saveFloatBinary((folder / (id + "_boxes.bin")).string(), boxes);
                edge::trt::saveFloatBinary((folder / (id + "_scores.bin")).string(), scores);
                const double ratio = static_cast<double>(node["ratio"]);
                const auto detections = rtmdet::postprocess(boxes, scores, ratio);
                std::ofstream file(folder / (id + "_detections.csv"));
                file << std::setprecision(17);
                for (const auto& detection : detections) {
                    file << detection[0] << ',' << detection[1] << ',' << detection[2] << ',' << detection[3] << ',' << detection[4] << '\n';
                }
                if (!file) {
                    throw std::runtime_error("Cannot write detections");
                }
            }
            std::cout << "Completed " << cases["samples"].size() << " cases, " << mode << '\n';
        } else {
            throw std::runtime_error("Invalid command");
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
