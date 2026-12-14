// D1/D2独立范围干预：严格匹配逻辑Tensor、复用原Entropy cache，保留构建前范围应用审计。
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

class Logger : public nvinfer1::ILogger {
    void log(Severity severity, const char* message) noexcept override {
        if (severity <= Severity::kINFO) {
            std::cerr << message << '\n';
        }
    }
};

class CacheOnlyCalibrator final : public nvinfer1::IInt8EntropyCalibrator2 {
public:
    explicit CacheOnlyCalibrator(const std::string& path) {
        std::ifstream file(path, std::ios::binary);
        bytes_ = std::vector<char>{std::istreambuf_iterator<char>(file), {}};
        if (bytes_.empty()) {
            throw std::runtime_error("Empty original calibration cache");
        }
    }
    int getBatchSize() const noexcept override { return 1; }
    bool getBatch(void*[], const char*[], int) noexcept override {
        ++batchRequests;
        return false;
    }
    const void* readCalibrationCache(std::size_t& length) noexcept override {
        ++cacheReads;
        length = bytes_.size();
        return bytes_.data();
    }
    void writeCalibrationCache(const void*, std::size_t) noexcept override {
        ++cacheWrites;
    }
    int cacheReads = 0;
    int cacheWrites = 0;
    int batchRequests = 0;
private:
    std::vector<char> bytes_;
};

void applyRanges(
    nvinfer1::INetworkDefinition& network,
    const cv::FileNode& ranges,
    const std::string& auditPath
) {
    std::map<std::string, std::set<nvinfer1::ITensor*>> tensors;
    auto add = [&](nvinfer1::ITensor* tensor) {
        if (tensor && tensor->getName()) {
            tensors[tensor->getName()].insert(tensor);
        }
    };
    for (int i = 0; i < network.getNbInputs(); ++i) {
        add(network.getInput(i));
    }
    for (int i = 0; i < network.getNbLayers(); ++i) {
        auto* layer = network.getLayer(i);
        for (int j = 0; j < layer->getNbInputs(); ++j) {
            add(layer->getInput(j));
        }
        for (int j = 0; j < layer->getNbOutputs(); ++j) {
            add(layer->getOutput(j));
        }
    }
    cv::FileStorage audit(auditPath, cv::FileStorage::WRITE | cv::FileStorage::FORMAT_JSON);
    if (!audit.isOpened()) {
        throw std::runtime_error("Cannot write range audit");
    }
    audit << "network_layers" << network.getNbLayers() << "ranges" << "[";
    std::set<std::string> requestedNames;
    std::set<nvinfer1::ITensor*> configured;
    for (const auto& range : ranges) {
        const std::string name = range["name"];
        const double requested = range["R"];
        const float radius = static_cast<float>(requested);
        std::vector<int> expected;
        range["shape"] >> expected;
        if (!requestedNames.insert(name).second || !std::isfinite(radius) || radius <= 0) {
            throw std::runtime_error("Duplicate name or invalid range: " + name);
        }
        const auto found = tensors.find(name);
        if (found == tensors.end() || found->second.size() != 1) {
            audit << "{" << "name" << name << "status" << "missing_or_ambiguous" << "}";
            audit << "]";
            audit.release();
            throw std::runtime_error("Missing or ambiguous Tensor: " + name);
        }
        auto* tensor = *found->second.begin();
        const auto dimensions = tensor->getDimensions();
        bool shapeMatches = dimensions.nbDims == static_cast<int>(expected.size());
        for (int i = 0; shapeMatches && i < dimensions.nbDims; ++i) {
            shapeMatches = dimensions.d[i] == expected[i];
        }
        if (!shapeMatches || tensor->getType() != nvinfer1::DataType::kFLOAT || !configured.insert(tensor).second) {
            throw std::runtime_error("Tensor shape/type/alias conflict: " + name);
        }
        const bool hadRange = tensor->dynamicRangeIsSet();
        const float oldMinimum = hadRange ? tensor->getDynamicRangeMin() : 0;
        const float oldMaximum = hadRange ? tensor->getDynamicRangeMax() : 0;
        if (hadRange && (oldMinimum != -radius || oldMaximum != radius)) {
            throw std::runtime_error("Existing dynamic range conflict: " + name);
        }
        const bool applied = tensor->setDynamicRange(-radius, radius);
        const bool verified = applied && tensor->dynamicRangeIsSet() &&
            tensor->getDynamicRangeMin() == -radius && tensor->getDynamicRangeMax() == radius;
        audit << "{" << "name" << name << "requested_R" << requested << "shape" << expected;
        audit << "had_range" << static_cast<int>(hadRange) << "old_min" << oldMinimum << "old_max" << oldMaximum;
        audit << "applied_min" << tensor->getDynamicRangeMin() << "applied_max" << tensor->getDynamicRangeMax();
        audit << "set_success" << static_cast<int>(applied) << "readback_verified" << static_cast<int>(verified) << "}";
        if (!verified) {
            throw std::runtime_error("setDynamicRange/readback failed: " + name);
        }
    }
    audit << "]" << "unique_tensor_count" << static_cast<int>(configured.size());
    audit.release();
    if (configured.size() != 128) {
        throw std::runtime_error("Expected 128 unique configured Tensor pointers");
    }
}

int main(int argc, char** argv) {
    try {
        if (argc != 3) {
            throw std::runtime_error("Usage: rtmdet_range_intervention config.json output_directory");
        }
        const std::filesystem::path folder(argv[2]);
        std::filesystem::create_directories(folder);
        const auto enginePath = folder / "model.engine";
        if (std::filesystem::exists(enginePath) || std::filesystem::exists(folder / "range-application.json")) {
            throw std::runtime_error("Preserve existing experiment outputs");
        }
        cv::FileStorage config(argv[1], cv::FileStorage::READ);
        const std::string model = config["onnx"];
        const std::string cache = config["cache"];
        const std::string modelHash = config["onnx_sha256"];
        const std::string cacheHash = config["cache_sha256"];
        const auto configHash = rtmdet::fileHash(argv[1]);
        if (!config.isOpened() || rtmdet::fileHash(model) != modelHash || rtmdet::fileHash(cache) != cacheHash ||
            config["ranges"].size() != 128 || static_cast<int>(config["workspace_mib"]) != 2048 ||
            static_cast<int>(config["tf32"]) != 0 || static_cast<int>(config["fp16_fallback"]) != 1) {
            throw std::runtime_error("Invalid D1/D2 configuration or source identity");
        }
        CacheOnlyCalibrator calibrator(cache);
        edge::trt::BuildOptions options;
        options.onnxPath = model;
        options.enginePath = enginePath.string();
        options.precision = edge::trt::Precision::INT8;
        options.int8Fp16Fallback = true;
        options.tf32 = false;
        options.workspaceBytes = 2ULL * 1024 * 1024 * 1024;
        options.calibrator = &calibrator;
        const std::vector<int> shape{1, 3, 320, 320};
        options.inputs = {{"input", shape, shape, shape, shape, shape}};
        options.outputs = {{"1442", {1, 2100, 4}}, {"1415", {1, 2100, 1}}};
        options.configureNetwork = [&](nvinfer1::INetworkDefinition& network) {
            applyRanges(network, config["ranges"], (folder / "range-application.json").string());
        };
        Logger logger;
        edge::trt::buildEngine(options, logger);
        if (calibrator.cacheReads == 0 || calibrator.batchRequests != 0 || calibrator.cacheWrites != 0) {
            throw std::runtime_error("Cache-only contract failed; engine is not an accepted D experiment");
        }
        const auto bytes = edge::trt::loadEngineFile(enginePath.string());
        std::unique_ptr<nvinfer1::IRuntime> runtime(nvinfer1::createInferRuntime(logger));
        std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime->deserializeCudaEngine(bytes.data(), bytes.size()));
        if (!engine) {
            throw std::runtime_error("Cannot reload Engine");
        }
        std::unique_ptr<nvinfer1::IEngineInspector> inspector(engine->createEngineInspector());
        std::ofstream layers(folder / "layers.json");
        layers << inspector->getEngineInformation(nvinfer1::LayerInformationFormat::kJSON);
        layers.close();
        if (!layers || rtmdet::fileHash(model) != modelHash || rtmdet::fileHash(cache) != cacheHash || rtmdet::fileHash(argv[1]) != configHash) {
            throw std::runtime_error("Output or source identity failed");
        }
        cv::FileStorage meta((folder / "build-meta.json").string(), cv::FileStorage::WRITE | cv::FileStorage::FORMAT_JSON);
        meta << "engine_sha256" << rtmdet::fileHash(enginePath) << "original_cache_sha256" << cacheHash;
        meta << "config_sha256" << configHash << "onnx_sha256" << modelHash;
        meta << "cache_reads" << calibrator.cacheReads << "cache_writes" << calibrator.cacheWrites << "batch_requests" << calibrator.batchRequests;
        meta << "applied_range_count" << 128 << "algorithm" << "IInt8EntropyCalibrator2/cache-only";
        meta.release();
        std::cout << "Built with 128 audited ranges; original cache reused; zero calibration batches\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
