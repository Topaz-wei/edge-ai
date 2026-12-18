#include "edge/video/config.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <unistd.h>
namespace fs=std::filesystem;
int main() {
    const auto dir=fs::temp_directory_path()/("edge-config-"+std::to_string(getpid()));
    fs::create_directories(dir);
    try {
        const auto path=dir/"run.yaml";
        auto write=[&](const std::string& text){std::ofstream(path)<<"%YAML:1.0\n---\n"<<text;};
        const std::string valid="schema_version: 1\nsource: \"clip.mp4\"\ndisplay: 0\nmax_frames: 3\nmodels:\n  - { id: person, type: yolo, engine: \"model.plan\", input_stage: business, graph: 1 }\n";
        write(valid);
        const auto c=edge::video::loadConfig(path);
        if(c.models.size()!=1 || c.models[0].engine!=dir/"model.plan" || c.source!=(dir/"clip.mp4").string() || c.display || c.maxFrames!=3) throw std::runtime_error("Config parsing/path mismatch");
        auto old=fs::current_path(); fs::current_path("/tmp");
        const auto other=edge::video::loadConfig(path); fs::current_path(old);
        if(other.models[0].engine!=c.models[0].engine) throw std::runtime_error("cwd changes path");
        auto rejects=[&](const std::string& text){write(text); bool bad=false;try {edge::video::loadConfig(path);}catch(const std::exception&){bad=true;}if(!bad)throw std::runtime_error("Accepted invalid config: "+text);};
        for (const std::string value : {"4294967297", "-4294967295", "0x100000001"}) {
            auto overflow = valid;
            overflow.replace(overflow.find("max_frames: 3"), 13, "max_frames: " + value);
            rejects(overflow);
        }
        for (const std::string field : {"schema_version: 1", "display: 0", "graph: 1"}) {
            auto overflow=valid;
            const auto start=overflow.find(field);
            overflow.replace(start,field.size(),field.substr(0,field.find(':')+1)+" 4294967297");
            rejects(overflow);
        }
        auto quoted=valid;
        quoted.replace(quoted.find("clip.mp4"),8,"4294967297.mp4");
        write(quoted);
        if(edge::video::loadConfig(path).source!=(dir/"4294967297.mp4").string())
            throw std::runtime_error("Quoted path incorrectly treated as integer");
        auto apostrophe=valid;
        apostrophe.replace(apostrophe.find("\"clip.mp4\""),10,"clip's.mp4");
        apostrophe.replace(apostrophe.find("max_frames: 3"),13,"max_frames: 4294967297");
        rejects(apostrophe);
        const std::string scene =
            "schema_version: 1\nsource: clip.mp4\nmodels:\n"
            "  - id: scene\n    type: person_hands\n    engine: person.plan\n";
        write(scene + "    parallel: 1\n    pose_cuda: 1\n    detector_cuda: 2\n    detector_graph: 1\n    pose_graph: 1\n    auxiliary_engines: { detector: det.plan, pose: pose.plan }\n");
        const auto model = edge::video::loadConfig(path).models.at(0);
        if (c.models[0].poseCuda || !model.poseCuda || !model.parallel ||
            model.detectorCuda != 2 || c.models[0].detectorCuda || !model.detectorGraph || !model.poseGraph ||
            model.auxiliaryEngines.at("pose") != dir / "pose.plan" ||
            model.auxiliaryEngines.at("detector") != dir / "det.plan") {
            throw std::runtime_error("Composite model configuration mismatch");
        }
        if (!model.poseAffineCuda) {
            throw std::runtime_error("H5.9 default changed");
        }
        const auto gpuNms = scene + "    pose_cuda: 1\n    detector_cuda: 2\n";
        write(gpuNms + "    detector_pinned: 1\n    pose_pinned: 1\n");
        const auto pinned = edge::video::loadConfig(path).models.at(0);
        if (!pinned.detectorPinned || !pinned.posePinned || model.detectorPinned || model.posePinned) {
            throw std::runtime_error("Pinned results setting mismatch");
        }
        rejects(scene + "    detector_pinned: 1\n");
        rejects(scene + "    pose_pinned: 1\n");
        rejects(gpuNms + "    detector_pinned: 2\n");
        rejects(gpuNms + "    pose_pinned: -1\n");
        write(gpuNms + "    pose_affine_cuda: 0\n");
        if (edge::video::loadConfig(path).models.at(0).poseAffineCuda) {
            throw std::runtime_error("H5.9A must use CPU affine");
        }
        rejects(gpuNms + "    pose_affine_cuda: 2\n");
        rejects(scene + "    detector_cuda: 2\n    pose_affine_cuda: 1\n");
        rejects(scene + "    pose_cuda: 1\n    detector_cuda: 1\n    pose_affine_cuda: 0\n");
        rejects(scene + "    detector_cuda: 3\n");
        rejects(scene + "    detector_cuda: -1\n");
        rejects("schema_version: 1\nsource: clip.mp4\nmodels:\n"
                "  - { id: y, type: yolo, engine: y.plan, detector_cuda: 1 }\n");
        rejects(scene + "    detector_graph: 2\n");
        write(scene + "    pose_fixed_batches: 1\n");
        const auto fixed = edge::video::loadConfig(path).models.at(0);
        if (!fixed.poseFixedBatches || fixed.poseGraph || model.poseFixedBatches) {
            throw std::runtime_error("Fixed batch setting must be independent from Graph");
        }
        rejects(scene + "    pose_fixed_batches: 2\n");
        rejects("schema_version: 1\nsource: clip.mp4\nmodels:\n"
                "  - { id: boxes, type: person_hand_boxes, engine: x, pose_fixed_batches: 1 }\n");
        rejects(scene + "    pose_graph: -1\n");
        rejects("schema_version: 1\nsource: clip.mp4\nmodels:\n"
                "  - { id: y, type: yolo, engine: y.plan, detector_graph: 1 }\n");
        rejects(scene + "    pose_cuda: 2\n");
        rejects("schema_version: 1\nsource: clip.mp4\nmodels:\n"
                "  - { id: y, type: yolo, engine: y.plan, pose_cuda: 1 }\n");
        rejects(scene + "    parallel: 2\n");
        rejects(scene + "    auxiliary_engines: [det.plan]\n");
        rejects(scene + "    auxiliary_engines: { pose: a, pose: b }\n");
        write(valid + "progress_log: 0\n");
        if (!c.progressLog || edge::video::loadConfig(path).progressLog) {
            throw std::runtime_error("Progress log setting mismatch");
        }
        rejects(valid + "progress_log: 2\n");
        rejects(valid+"typo: 3\n");
        rejects("schema_version: 2\nsource: x\nmodels: []\n");
        rejects("schema_version: 1\nsource: x\nmodels: []\n");
        rejects(valid+"capture_width: 640\n");
        rejects(valid+"max_frames: 0\n");
        rejects(valid+"display: \"false\"\n");
        rejects(valid+"  - { id: person, type: yolo, engine: x, input_stage: business }\n");
        auto bad=valid; bad.replace(bad.find("graph: 1"),8,"graph: 2"); rejects(bad);
        write("schema_version: 1\nsource: \"0\"\nmodels:\n  - { id: person, type: yolo, engine: x, input_stage: camera }\n");
        if(!edge::video::loadConfig(path).camera) throw std::runtime_error("Camera not recognized");
        fs::remove_all(dir); std::cout<<"Strict config and path tests passed\n";
    } catch(const std::exception& e) { fs::remove_all(dir); std::cerr<<e.what()<<'\n'; return 1; }
}
