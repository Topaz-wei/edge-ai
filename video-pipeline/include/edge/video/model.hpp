#pragma once
#include "edge/video/config.hpp"
#include <opencv2/core.hpp>
#include <functional>
#include <map>
#include <memory>
#include <cstdint>
namespace edge::video {
// Owns a reference-counted image header. Pixels stay immutable until consumption finishes.
struct Frame { cv::Mat bgr; uint64_t id; double timestampMs; };
struct Keypoint {
    cv::Point2f position;
    float score;
    bool valid;
};
struct DetectionResult {
    cv::Rect2f box;
    int classId;
    float score;
    std::string label;
    std::vector<Keypoint> points;
    // 由适配器提供骨架拓扑，公共绘制层无需了解具体关节顺序。
    std::vector<std::pair<std::size_t, std::size_t>> edges;
};
struct ClassificationResult { int classId; float score; std::string label; };
struct ModelResult {
    std::vector<DetectionResult> detections;
    std::vector<ClassificationResult> classifications;
    std::map<std::string,double> timingsMs;
    std::map<std::string,std::size_t> counts;
};
// Model-specific subclasses own CPU-prepared tensors/images and mapping metadata.
struct PreparedInput {
    explicit PreparedInput(const Frame& frame):source(frame){}
    virtual ~PreparedInput()=default;
    Frame source;
};
struct PreparedFrame {
    Frame source;
    std::vector<std::unique_ptr<PreparedInput>> inputs;
};
class IModel {
public:
    virtual ~IModel()=default;
    virtual void validateFrame(const cv::Mat&) const {}
    // CPU-only; may run concurrently with infer on this same instance. Never
    // mutate shared inference buffers or source pixels; return per-frame storage.
    virtual std::unique_ptr<PreparedInput> prepare(const Frame& frame) const {
        return std::make_unique<PreparedInput>(frame);
    }
    // Consumes prepared data; GPU submission/transfers and result packaging live here.
    // Calls to infer on a given instance remain serialized.
    virtual ModelResult infer(const PreparedInput& input)=0;
    // 一帧的完整消费入口。组合模型可在此调度独立分支，再合并结果。
    virtual ModelResult consume(const PreparedInput& input) {
        auto result = infer(input);
        runDependentStages(
            input,
            result
        );
        return result;
    }
    // 依赖前级结果的准备与推理在消费线程完成，期间仍持有原帧槽位。
    virtual void runDependentStages(
        const PreparedInput&,
        ModelResult&
    ) {}
};
using ModelFactory=std::function<std::unique_ptr<IModel>(const ModelConfig&)>;
using ModelRegistry=std::map<std::string,ModelFactory>;
struct InstanceResult { std::string id; ModelResult result; double wallMs; };
class ModelSet {
public:
    ModelSet(const std::vector<ModelConfig>& configs, const ModelRegistry& registry);
    void validateFrame(const cv::Mat& frame) const;
    PreparedFrame prepare(const Frame& frame) const;
    std::vector<InstanceResult> infer(const PreparedFrame& frame);
private:
    std::vector<std::pair<std::string,std::unique_ptr<IModel>>> models_;
};
}
