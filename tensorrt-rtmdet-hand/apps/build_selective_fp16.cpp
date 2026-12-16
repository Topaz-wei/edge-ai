// 本文件构建独立的模块级 Selective FP16 实验；模型分组、范围和约束来自冻结配置。
// 只复用原校准 cache，不添加诊断输出；保留解析层、范围、精度与实际 Inspector 证据。
#include "calibrator.hpp"
#include "edge/trt/builder.hpp"
#include "edge/trt/tensor_io.hpp"
#include <opencv2/core.hpp>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>

namespace {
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

class CacheOnly final : public nvinfer1::IInt8EntropyCalibrator2 {
public:
    explicit CacheOnly(const std::string& path) {
        std::ifstream file(
            path,
            std::ios::binary
        );
        bytes = {std::istreambuf_iterator<char>(file), {}};
        if (bytes.empty()) {
            throw std::runtime_error("Empty calibration cache");
        }
    }
    int getBatchSize() const noexcept override {
        return 1;
    }
    bool getBatch(
        void*[],
        const char*[],
        int
    ) noexcept override {
        ++batches;
        return false;
    }
    const void* readCalibrationCache(std::size_t& length) noexcept override {
        ++reads;
        length = bytes.size();
        return bytes.data();
    }
    void writeCalibrationCache(
        const void*,
        std::size_t
    ) noexcept override {
        ++writes;
    }
    int reads = 0;
    int writes = 0;
    int batches = 0;
private:
    std::vector<char> bytes;
};

void configure(
    nvinfer1::INetworkDefinition& network,
    const cv::FileStorage& config,
    const std::filesystem::path& folder
) {
    std::map<std::string, std::set<nvinfer1::ITensor*>> tensors;
    std::map<std::string, nvinfer1::ILayer*> layers;
    for (int i = 0; i < network.getNbLayers(); ++i) {
        auto* layer = network.getLayer(i);
        if (!layers.emplace(layer->getName(), layer).second) {
            throw std::runtime_error("Duplicate parsed layer name");
        }
        for (int j = 0; j < layer->getNbInputs(); ++j) {
            auto* tensor = layer->getInput(j);
            if (tensor) {
                tensors[tensor->getName()].insert(tensor);
            }
        }
        for (int j = 0; j < layer->getNbOutputs(); ++j) {
            auto* tensor = layer->getOutput(j);
            tensors[tensor->getName()].insert(tensor);
        }
    }
    cv::FileStorage audit(
        (folder / "application.json").string(),
        cv::FileStorage::WRITE | cv::FileStorage::FORMAT_JSON
    );
    if (!audit.isOpened()) {
        throw std::runtime_error("Cannot write application audit");
    }
    audit << "ranges" << "[";
    std::set<nvinfer1::ITensor*> configured;
    for (const auto& row : config["ranges"]) {
        const std::string name = row["name"];
        const float radius = static_cast<float>(static_cast<double>(row["R"]));
        std::vector<int> shape;
        row["shape"] >> shape;
        if (tensors[name].size() != 1 || !std::isfinite(radius) || radius <= 0) {
            throw std::runtime_error("Invalid range target: " + name);
        }
        auto* tensor = *tensors[name].begin();
        const auto dims = tensor->getDimensions();
        if (!configured.insert(tensor).second || dims.nbDims != static_cast<int>(shape.size()) ||
            tensor->getType() != nvinfer1::DataType::kFLOAT || tensor->dynamicRangeIsSet()) {
            throw std::runtime_error("Invalid range identity: " + name);
        }
        for (int i = 0; i < dims.nbDims; ++i) {
            if (dims.d[i] != shape[i]) {
                throw std::runtime_error("Range shape mismatch: " + name);
            }
        }
        const bool applied = tensor->setDynamicRange(
            -radius,
            radius
        );
        if (!applied || !tensor->dynamicRangeIsSet() ||
            tensor->getDynamicRangeMin() != -radius || tensor->getDynamicRangeMax() != radius) {
            throw std::runtime_error("Range readback failed: " + name);
        }
        audit << "{" << "name" << name << "R" << radius << "verified" << 1 << "}";
    }
    audit << "]" << "constraints" << "[";
    std::set<std::string> selected;
    for (const auto& row : config["constraints"]) {
        const std::string name = row["name"];
        const std::string precision = row["precision"];
        const auto found = layers.find(name);
        if (found == layers.end() || !selected.insert(name).second ||
            (precision != "fp16" && precision != "fp32")) {
            throw std::runtime_error("Invalid precision target: " + name);
        }
        auto* layer = found->second;
        const auto type = precision == "fp16" ? nvinfer1::DataType::kHALF : nvinfer1::DataType::kFLOAT;
        layer->setPrecision(type);
        audit << "{" << "name" << name << "precision" << precision << "outputs" << "[";
        for (int j = 0; j < layer->getNbOutputs(); ++j) {
            auto* tensor = layer->getOutput(j);
            // 对外维持 FP32 I/O；内部计算块输出保护为指定浮点类型。
            const auto outputType = tensor->isNetworkOutput() ? nvinfer1::DataType::kFLOAT : type;
            if (tensor->getType() != nvinfer1::DataType::kFLOAT) {
                throw std::runtime_error("Constraint targets nonfloating tensor");
            }
            layer->setOutputType(
                j,
                outputType
            );
            if (!layer->outputTypeIsSet(j) || layer->getOutputType(j) != outputType) {
                throw std::runtime_error("Output precision readback failed");
            }
            audit << "{" << "name" << tensor->getName() << "type" << static_cast<int>(outputType) << "}";
        }
        if (!layer->precisionIsSet() || layer->getPrecision() != type) {
            throw std::runtime_error("Precision readback failed");
        }
        audit << "]" << "verified" << 1 << "}";
    }
    audit << "]" << "parsed_layer_count" << network.getNbLayers();
    audit << "range_count" << static_cast<int>(configured.size());
    audit << "constraint_count" << static_cast<int>(selected.size());
}
}

int main(
    int argc,
    char** argv
) {
    try {
        if (argc != 3) {
            throw std::runtime_error("Usage: rtmdet_selective_fp16 config.json output_directory");
        }
        const std::filesystem::path folder(argv[2]);
        const auto enginePath = folder / "model.engine";
        if (std::filesystem::exists(enginePath) || std::filesystem::exists(folder / "application.json")) {
            throw std::runtime_error("Preserve existing experiment outputs");
        }
        cv::FileStorage config(
            argv[1],
            cv::FileStorage::READ
        );
        if (!config.isOpened()) {
            throw std::runtime_error("Cannot open experiment configuration");
        }
        const std::string model = config["onnx"];
        const std::string cache = config["cache"];
        const std::string modelHash = config["onnx_sha256"];
        const std::string cacheHash = config["cache_sha256"];
        const std::string mode = config["mode"];
        const bool int8 = mode != "fp16_control";
        const auto configHash = rtmdet::fileHash(argv[1]);
        if (rtmdet::fileHash(model) != modelHash || rtmdet::fileHash(cache) != cacheHash ||
            config["ranges"].size() != (int8 ? 128U : 0U)) {
            throw std::runtime_error("Source identity or range count mismatch");
        }
        CacheOnly calibrator(cache);
        edge::trt::BuildOptions options;
        options.onnxPath = model;
        options.enginePath = enginePath.string();
        options.precision = int8 ? edge::trt::Precision::INT8 : edge::trt::Precision::FP16;
        options.int8Fp16Fallback = true;
        options.obeyPrecisionConstraints = !config["constraints"].empty();
        options.tf32 = false;
        options.workspaceBytes = 2ULL * 1024 * 1024 * 1024;
        options.calibrator = int8 ? &calibrator : nullptr;
        const std::vector<int> shape{1, 3, 320, 320};
        options.inputs = {{"input", shape, shape, shape, shape, shape}};
        options.outputs = {{"1442", {1, 2100, 4}}, {"1415", {1, 2100, 1}}};
        options.configureNetwork = [&](nvinfer1::INetworkDefinition& network) {
            configure(
                network,
                config,
                folder
            );
        };
        Logger logger;
        edge::trt::buildEngine(
            options,
            logger
        );
        if ((int8 && calibrator.reads == 0) || calibrator.batches != 0 || calibrator.writes != 0) {
            throw std::runtime_error("Cache-only contract failed");
        }
        const auto bytes = edge::trt::loadEngineFile(enginePath.string());
        std::unique_ptr<nvinfer1::IRuntime> runtime(nvinfer1::createInferRuntime(logger));
        std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(
            bytes.data(),
            bytes.size()
        ));
        if (!engine) {
            throw std::runtime_error("Cannot reload engine");
        }
        std::unique_ptr<nvinfer1::IEngineInspector> inspector(engine->createEngineInspector());
        std::ofstream layers(folder / "layers.json");
        layers << inspector->getEngineInformation(nvinfer1::LayerInformationFormat::kJSON);
        layers.close();
        if (!layers || rtmdet::fileHash(model) != modelHash || rtmdet::fileHash(cache) != cacheHash ||
            rtmdet::fileHash(argv[1]) != configHash) {
            throw std::runtime_error("Output or source identity failed");
        }
        cv::FileStorage meta(
            (folder / "build-meta.json").string(),
            cv::FileStorage::WRITE | cv::FileStorage::FORMAT_JSON
        );
        meta << "engine_sha256" << rtmdet::fileHash(enginePath);
        meta << "config_sha256" << configHash << "cache_sha256" << cacheHash;
        meta << "cache_reads" << calibrator.reads << "cache_writes" << calibrator.writes;
        meta << "batch_requests" << calibrator.batches;
        meta << "obey_precision_constraints" << static_cast<int>(options.obeyPrecisionConstraints);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
