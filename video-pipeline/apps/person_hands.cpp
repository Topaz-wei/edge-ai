// 同帧人体与手部检测。姿态分支使用本帧手框和未绘制的业务图，最后统一映射回源帧。
#include "edge/video/model.hpp"
#include "edge/video/engine_artifact.hpp"
#include "edge/trt/runner.hpp"
#include "include/nvtx_range.hpp"
#include "include/yolo_video_geometry.hpp"
#include "include/yolo_video_model.hpp"
#include "include/yolo_video_preprocess.hpp"
#include "reference.hpp"
#include "cuda_detector.hpp"
#include "rtmpose/cuda_pose.hpp"
#include "rtmpose/batch_runners.hpp"
#include <chrono>
#include "detector_worker.hpp"
#include <iostream>
#include <iterator>

namespace {
using namespace edge::video;
using Clock = std::chrono::steady_clock;
using Runner = edge::trt::Runner;

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

struct Inputs final : PreparedInput {
    Inputs(
        const Frame& frame,
        const std::string& stage,
        bool prepareDetector
    ) : PreparedInput(frame) {
        image = video::toBusinessFrame(
            frame.bgr,
            stage
        );
        if (prepareDetector) {
            detector = rtmdet::preprocess(image);
        }
    }
    cv::Mat image;
    std::vector<float> detector;
    std::unique_ptr<PreparedInput> person;
};

void checkShape(
    const edge::trt::TensorInfo& info,
    const std::vector<int>& expected
) {
    const auto& shape = info.shape;
    if (shape.nbDims != static_cast<int>(expected.size()) || !std::equal(
        expected.begin(),
        expected.end(),
        shape.d
    )) {
        throw std::runtime_error("Unexpected tensor shape: " + info.name);
    }
}

void audit(
    Runner& runner,
    const std::filesystem::path& path
) {
    if (runner.inputInfo().name != "input" || runner.tensors().size() != 3) {
        throw std::runtime_error("Unexpected hand engine I/O: " + path.string());
    }
    const auto info = inspectEngineArtifact(
        path,
        {{"io_dtype", "float32"}}
    );
    std::cout << path << " sha256=" << info.at("engine_sha256") << '\n';
}

class PersonHands final : public IModel {
public:
    explicit PersonHands(const ModelConfig& config)
        : stage_(config.inputStage),
          detector_(config.auxiliaryEngines.at("detector").string()) {
        ModelConfig personConfig = config;
        personConfig.inputStage = "business";
        personConfig.type = "yolo";
        personConfig.parallel = false;
        personConfig.poseCuda = false;
        personConfig.detectorGraph = false;
        personConfig.poseGraph = false;
        personConfig.posePinned = false;
        personConfig.detectorPinned = false;
        personConfig.poseFixedBatches = false;
        personConfig.auxiliaryEngines.clear();
        personConfig.detectorCuda = 0;
        person_ = makeSceneYolo(personConfig);
        if (config.parallel) {
            worker_ = std::make_unique<scene::DetectorWorker>();
        }
        checkShape(
            detector_.inputInfo(),
            {1, 3, 320, 320}
        );
        checkShape(
            detector_.tensorInfo("1442"),
            {1, 2100, 4}
        );
        checkShape(
            detector_.tensorInfo("1415"),
            {1, 2100, 1}
        );
        audit(
            detector_,
            config.auxiliaryEngines.at("detector")
        );
        if (config.detectorCuda) {
            cudaDetector_ = std::make_unique<rtmdet::CudaDetector>(
                detector_,
                config.detectorPinned
            );
            gpuNms_ = config.detectorCuda == 2;
            gpuAffine_ = gpuNms_ && config.poseCuda && config.poseAffineCuda;
        }
        std::cout << "Detector CUDA mode=" << config.detectorCuda << '\n';
        std::cout << "Pinned results detector=" << config.detectorPinned
                  << " pose=" << config.posePinned << '\n';
        if (config.detectorGraph) {
            try {
                detector_.prepareGraph();
                detectorGraph_ = true;
            } catch (const std::exception& error) {
                std::cerr << "RTMDet Graph fallback: " << error.what() << '\n';
            }
        }
        // 双检测对照组不加载姿态引擎，也不分配相关设备缓冲。
        if (config.type == "person_hands") {
            const auto& path = config.auxiliaryEngines.at("pose");
            std::size_t freeBefore = 0;
            std::size_t freeAfter = 0;
            std::size_t total = 0;
            edge::trt::checkCuda(
                cudaMemGetInfo(
                    &freeBefore,
                    &total
                ),
                "memory before pose"
            );
            const auto start = Clock::now();
            poses_ = std::make_unique<rtmpose::BatchRunners>(
                path.string(),
                detector_.stream(),
                config.poseFixedBatches,
                config.poseGraph
            );
            const double initMs = elapsed(start);
            edge::trt::checkCuda(
                cudaMemGetInfo(
                    &freeAfter,
                    &total
                ),
                "memory after pose"
            );
            // Jetson 上的全局空闲量会受其他进程影响，同时报告确定的 I/O 容量。
            std::cout << "Pose runners=" << (poses_->fixed() ? rtmpose::maxBatch : 1)
                      << " init_ms=" << initMs << " io_bytes=" << poses_->ioBytes()
                      << " free_delta=" << static_cast<long long>(freeBefore) - static_cast<long long>(freeAfter)
                      << '\n';
            audit(
                poses_->select(1),
                path
            );
            if (config.poseCuda) {
                cudaPose_ = std::make_unique<rtmpose::CudaPose>(
                    detector_.stream(),
                    config.posePinned
                );
            }
            std::cout << "Pose affine " << (gpuAffine_ ? "CUDA" : "CPU") << '\n';
            std::cout << "Pose processing " << (cudaPose_ ? "CUDA" : "CPU") << '\n';
        }
        std::cout << "Hand graphs detector=" << detectorGraph_
                  << " pose_batches=" << (poses_ && poses_->graph() ? rtmpose::maxBatch : 0) << '\n';
    }

    void validateFrame(const cv::Mat& image) const override {
        video::validateBusinessInput(
            image,
            stage_
        );
    }

    std::unique_ptr<PreparedInput> prepare(const Frame& frame) const override {
        auto inputs = std::make_unique<Inputs>(
            frame,
            stage_,
            !cudaDetector_
        );
        const Frame business{inputs->image, frame.id, frame.timestampMs};
        inputs->person = person_->prepare(business);
        return inputs;
    }

    ModelResult consume(const PreparedInput& input) override {
        const auto& inputs = dynamic_cast<const Inputs&>(input);
        const NvtxRange frameRange("Scene Branches");
        // 分支完成时刻共用消费入口的时间原点，工作线程只写自己的局部结果。
        const auto origin = Clock::now();
        // 上传后再分发两个分支，避免工作线程等到上一帧的事件。
        if (cudaDetector_) {
            cudaDetector_->upload(inputs.image);
        }
        const double uploadMs = cudaDetector_ ? elapsed(origin) : 0;
        auto detectPerson = [&] {
            const auto start = Clock::now();
            auto result = person_->inferShared(
                *inputs.person,
                cudaDetector_ ? cudaDetector_->image() : nullptr,
                cudaDetector_ ? cudaDetector_->ready() : nullptr
            );
            const auto finish = Clock::now();
            result.timingsMs["yolo"] = std::chrono::duration<double, std::milli>(finish - start).count();
            result.timingsMs["yolo_end"] = std::chrono::duration<double, std::milli>(finish - origin).count();
            return result;
        };

        // 两个分支只读同帧图像，分别持有结果。最后一个姿态批次完成后再等待人体分支。
        ModelResult hands;
        auto processHands = [&] {
            const NvtxRange handRange("Hand Branch");
            hands = detectHands(inputs);
            processPose(
                inputs,
                hands,
                cudaDetector_.get()
            );
            hands.timingsMs["hand_end"] = elapsed(origin);
        };
        ModelResult result;
        if (worker_) {
            result = worker_->execute(
                detectPerson,
                processHands
            );
        } else {
            result = detectPerson();
            processHands();
            result.timingsMs["join_wait"] = 0;
            result.counts["join_pending"] = 0;
        }

        const NvtxRange fusion("Scene Fusion");
        result.timingsMs["shared_upload"] = uploadMs;
        result.counts["person_count"] = result.detections.size();
        result.counts.merge(hands.counts);
        result.timingsMs.merge(hands.timingsMs);
        const double delta = result.timingsMs.at("yolo_end") - result.timingsMs.at("hand_end");
        result.timingsMs["branch_gap"] = std::abs(delta);
        result.counts["yolo_last"] = delta > 0;
        result.detections.insert(
            result.detections.end(),
            std::make_move_iterator(hands.detections.begin()),
            std::make_move_iterator(hands.detections.end())
        );
        const auto mapStart = Clock::now();
        const auto size = input.source.bgr.size();
        for (auto& detection : result.detections) {
            detection.box = yolo::toSourceBox(
                detection.box,
                size,
                stage_
            );
            if (stage_ == "camera") {
                for (auto& point : detection.points) {
                    const auto p = point.position;
                    point.position = {p.y * (size.width / 640.f), p.x * (size.height / 360.f)};
                }
            }
        }
        result.timingsMs["mapping"] = elapsed(mapStart);
        return result;
    }

    // 手部分支第一阶段只执行检测，不依赖人体框。
    ModelResult infer(const PreparedInput& input) override {
        const auto& inputs = dynamic_cast<const Inputs&>(input);
        if (cudaDetector_) {
            cudaDetector_->upload(inputs.image);
        }
        return detectHands(inputs);
    }

    ModelResult detectHands(const Inputs& inputs) {
        const auto start = Clock::now();
        if (cudaDetector_) {
            ModelResult result;
            cudaDetector_->prepare();
            detector_.enqueueDevice(detectorGraph_);
            const NvtxRange postprocessRange("Detector Finish");
            const auto hands = cudaDetector_->finish(gpuNms_);
            for (const auto& hand : hands) {
                result.detections.push_back({hand.box, 0, hand.score, "hand"});
            }
            result.timingsMs["rtmdet"] = elapsed(start);
            return result;
        }
        const auto raw = [&] {
            const NvtxRange inference("RTMDet Inference");
            return detector_.inferNamed(
                inputs.detector,
                nullptr,
                detectorGraph_
            );
        }();
        const auto boxes = rtmdet::postprocess(
            raw.at("1442"),
            raw.at("1415"),
            320.0 / inputs.image.rows
        );
        ModelResult result;
        result.timingsMs["rtmdet"] = elapsed(start);
        const cv::Rect2f bounds{0, 0, float(inputs.image.cols), float(inputs.image.rows)};
        for (const auto& box : boxes) {
            const cv::Rect2f rect{
                float(box[0]), float(box[1]), float(box[2] - box[0]), float(box[3] - box[1])
            };
            const auto clipped = rect & bounds;
            if (!clipped.empty()) {
                result.detections.push_back({clipped, 0, float(box[4]), "hand"});
            }
        }
        return result;
    }

    void runDependentStages(
        const PreparedInput& input,
        ModelResult& result
    ) override {
        // 独立调用可注入任意手框，不能借用上一帧的设备检测结果。
        processPose(
            dynamic_cast<const Inputs&>(input),
            result,
            nullptr
        );
    }

private:
    void processPose(
        const Inputs& inputs,
        ModelResult& result,
        const rtmdet::CudaDetector* shared
    ) {
        const NvtxRange downstream("Scene Downstream");
        std::vector<rtmpose::Region> regions;
        if (poses_) {
            for (const auto& detection : result.detections) {
                const auto& box = detection.box;
                regions.push_back(rtmpose::makeRegion({box.x, box.y, box.br().x, box.br().y}));
            }
        }
        result.counts["hand_count"] = result.detections.size();
        result.counts["pose_batches"] = 0;
        result.timingsMs["roi_prepare"] = 0;
        result.timingsMs["rtmpose"] = 0;
        for (std::size_t i = 0; i < regions.size(); i += rtmpose::maxBatch) {
            const auto start = Clock::now();
            const auto batch = rtmpose::prepareBatch(
                inputs.image,
                regions,
                i,
                !cudaPose_
            );
            auto& pose = poses_->select(batch.regions.size());
            try {
                if (cudaPose_) {
                    if (!shared && i == 0) {
                        cudaPose_->upload(inputs.image);
                    }
                    cudaPose_->prepare(
                        pose,
                        batch.regions,
                        shared ? shared->image() : nullptr,
                        shared && gpuAffine_ ? shared->boxes() + i : nullptr
                    );
                }
                result.timingsMs["roi_prepare"] += elapsed(start);
                const auto poseStart = Clock::now();
                inferPose(
                    pose,
                    batch,
                    result.detections.data() + i
                );
                result.timingsMs["rtmpose"] += elapsed(poseStart);
            } catch (...) {
                // 上传可能尚未完成，先等待流再归还业务图所在的槽位。
                if (cudaPose_) {
                    cudaStreamSynchronize(pose.stream());
                }
                throw;
            }
            ++result.counts["pose_batches"];
        }
    }

    void inferPose(
        Runner& pose,
        const rtmpose::Batch& batch,
        DetectionResult* hands
    ) {
        const NvtxRange poseRange("RTMPose Inference");
        std::vector<double> points;
        if (cudaPose_) {
            pose.enqueueDevice(poses_->graph());
            points = cudaPose_->decode(
                pose,
                batch.regions
            );
        } else {
            const auto raw = pose.inferNamed(
                batch.tensor,
                nullptr,
                poses_->graph()
            );
            points = rtmpose::decode(
                raw.at("simcc_x"),
                raw.at("simcc_y"),
                batch.regions
            );
        }
        for (std::size_t h = 0; h < batch.regions.size(); ++h) {
            auto& hand = hands[h];
            for (std::size_t j = 0; j < rtmpose::joints; ++j) {
                const auto index = (h * rtmpose::joints + j) * 6;
                hand.points.push_back({
                    {float(points[index + 2]), float(points[index + 3])},
                    float(points[index + 4]),
                    points[index + 5] != 0
                });
                // 每指四个关节，首关节连接腕点。
                if (j > 0) {
                    hand.edges.emplace_back(
                        j % 4 == 1 ? 0 : j - 1,
                        j
                    );
                }
            }
        }
    }

    std::string stage_;
    // 声明顺序保证借用流的姿态实例 先析构，再由 detector_ 释放手部分支的流。
    Runner detector_;
    std::unique_ptr<rtmdet::CudaDetector> cudaDetector_;
    bool gpuNms_ = false;
    bool gpuAffine_ = false;
    std::unique_ptr<rtmpose::BatchRunners> poses_;
    bool detectorGraph_ = false;
    std::unique_ptr<rtmpose::CudaPose> cudaPose_;
    std::unique_ptr<YoloVideoModel> person_;
    std::unique_ptr<scene::DetectorWorker> worker_;
};
}

std::unique_ptr<edge::video::IModel> makePersonHands(const edge::video::ModelConfig& config) {
    const auto& engines = config.auxiliaryEngines;
    if (config.type == "person_hand_boxes") {
        if (engines.size() != 1 || !engines.count("detector")) {
            throw std::runtime_error("person_hand_boxes requires only the detector auxiliary engine");
        }
    } else if (engines.size() != 2 || !engines.count("detector") || !engines.count("pose")) {
        throw std::runtime_error("person_hands requires detector and pose auxiliary engines");
    }
    return std::make_unique<PersonHands>(config);
}
