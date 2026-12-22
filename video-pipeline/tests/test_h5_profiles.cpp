// 使用正式配置解析器核对 H5 三套部署配置，无需摄像头、GPU 或本地模型文件。
#include "edge/video/config.hpp"

#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace {
using edge::video::VideoConfig;

void checkScene(
    const VideoConfig& config,
    bool replay
) {
    if (config.models.size() != 1 || config.progressLog || !config.output.empty()) {
        throw std::runtime_error("Unexpected output or scene count");
    }
    const auto& scene = config.models.front();
    if (scene.type != "person_hands" || scene.id != "scene" ||
        !scene.parallel || !scene.graph || !scene.poseCuda || scene.detectorCuda != 1 ||
        scene.detectorGraph != replay || scene.poseGraph || scene.poseFixedBatches ||
        scene.detectorPinned || scene.posePinned) {
        throw std::runtime_error("Unexpected H5.8 settings");
    }
    if (scene.inputStage != (replay ? "business" : "camera") || config.camera == replay) {
        throw std::runtime_error("Input geometry does not match source");
    }
    if (scene.auxiliaryEngines.size() != 2 || scene.auxiliaryEngines.at("pose").empty() ||
        scene.auxiliaryEngines.at("detector").empty()) {
        throw std::runtime_error("Missing hand engines");
    }
    if (!replay && (config.captureWidth != 1280 || config.captureHeight != 720 ||
                    config.captureFps != 30 || config.captureBuffers != 2 || config.captureFourcc != "MJPG")) {
        throw std::runtime_error("Unexpected camera format");
    }
}
}

int main() {
    try {
        const std::filesystem::path root = "configs";
        const auto live = edge::video::loadConfig(root / "person-hands.yaml");
        const auto bench = edge::video::loadConfig(root / "person-hands-benchmark.yaml");
        const auto replay = edge::video::loadConfig(root / "person-hands-replay.yaml");
        for (const auto* profile : {&live, &bench, &replay}) {
            checkScene(
                *profile,
                profile == &replay
            );
            const auto& scene = profile->models.front();
            if (scene.engine != live.models.front().engine ||
                scene.auxiliaryEngines != live.models.front().auxiliaryEngines) {
                throw std::runtime_error("Engine paths differ across profiles");
            }
        }
        if (!live.display || live.maxFrames || !live.timingCsv.empty() ||
            bench.display || bench.maxFrames != 900 || bench.timingCsv.empty() ||
            bench.source != live.source || replay.display || replay.maxFrames || !replay.timingCsv.empty()) {
            throw std::runtime_error("Unexpected preview, benchmark or replay policy");
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
