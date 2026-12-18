// 在仓库根目录运行。对照冻结手框和独立 YOLO，验证同帧串行与并发结果。
#include "edge/video/model.hpp"
#include "include/yolo_video_model.hpp"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <sstream>

using namespace edge::video;
std::unique_ptr<IModel> makePersonHands(const ModelConfig&);

namespace {
void checkEqual(
    const DetectionResult& a,
    const DetectionResult& b
) {
    if (a.label != b.label || a.box != b.box || a.score != b.score ||
        a.edges != b.edges || a.points.size() != b.points.size()) {
        throw std::runtime_error("Detection mismatch");
    }
    for (std::size_t j = 0; j < a.points.size(); ++j) {
        const auto& p = a.points[j];
        const auto& q = b.points[j];
        if (p.position != q.position || p.valid != q.valid || p.score != q.score) {
            throw std::runtime_error("Keypoint mismatch");
        }
    }
}

std::size_t checkHands(
    const std::string& id,
    const ModelResult& result,
    std::size_t people
) {
    std::ifstream file("tensorrt-rtmdet-hand/validation/h1-h2/fp16-image/" + id + "_detections.csv");
    if (!file) {
        throw std::runtime_error("Missing reference: " + id);
    }
    std::size_t index = people;
    std::string line;
    while (std::getline(
        file,
        line
    )) {
        std::replace(
            line.begin(),
            line.end(),
            ',',
            ' '
        );
        std::istringstream row(line);
        float x1, y1, x2, y2, score;
        if (!(row >> x1 >> y1 >> x2 >> y2 >> score)) {
            throw std::runtime_error("Invalid reference: " + id);
        }
        const cv::Rect2f bounds{0, 0, 360, 640};
        const cv::Rect2f raw{x1, y1, x2 - x1, y2 - y1};
        const auto box = raw & bounds;
        if (box.empty()) {
            continue;
        }
        const auto& hand = result.detections.at(index++);
        if (hand.label != "hand" || hand.box != box || std::abs(hand.score - score) > 1e-5 ||
            hand.points.size() != 21 || hand.edges.size() != 20) {
            throw std::runtime_error("Hand mismatch: " + id);
        }
    }
    if (index != result.detections.size()) {
        throw std::runtime_error("Extra hands: " + id);
    }
    return index - people;
}
}

int main() {
    try {
        const auto deployment = loadConfig("configs/person-hands.yaml");
        const auto& scene = deployment.models.at(0);
        // 实时部署采用 H5.8，手部 Graph、固定批次和结果锁页只用于对照。
        if (deployment.progressLog || !scene.parallel || !scene.poseCuda || !scene.graph ||
            scene.detectorCuda != 1 || scene.detectorGraph || scene.poseGraph ||
            scene.poseFixedBatches || scene.detectorPinned || scene.posePinned) {
            throw std::runtime_error("Unexpected person_hands deployment settings");
        }
        auto serial = scene;
        serial.detectorCuda = 0;
        serial.parallel = false;
        serial.poseCuda = false;
        serial.inputStage = "business";
        auto parallel = serial;
        parallel.id = "parallel";
        parallel.parallel = true;
        auto cuda = parallel;
        cuda.id = "cuda";
        cuda.poseCuda = true;
        cuda.detectorGraph = true;
        cuda.poseGraph = true;
        cuda.detectorCuda = 2;
        auto shared = parallel;
        shared.id = "shared";
        shared.poseCuda = true;
        shared.detectorCuda = 1;
        shared.detectorPinned = true;
        shared.posePinned = true;
        auto hybrid = shared;
        hybrid.detectorPinned = false;
        hybrid.posePinned = false;
        hybrid.id = "hybrid";
        hybrid.detectorCuda = 2;
        hybrid.poseAffineCuda = false;
        auto person = loadConfig("configs/yolo-video.yaml").models.at(0);
        person.inputStage = "business";
        const ModelRegistry registry{{"person_hands", makePersonHands}, {"yolo", makeYoloModel}};
        ModelSet models(
            {serial, parallel, person, cuda, shared, hybrid},
            registry
        );
        const std::string base = "tensorrt-rtmdet-hand/datasets/development_set/images/";
        auto camera = cuda;
        camera.inputStage = "camera";
        camera.detectorGraph = false;
        camera.poseGraph = false;
        camera.poseFixedBatches = true;
        camera.detectorPinned = true;
        camera.posePinned = true;
        ModelSet cameraModels(
            {camera},
            registry
        );
        std::size_t hands = 0;
        for (unsigned i = 1; i <= 46; ++i) {
            const auto id = cv::format(
                "DEV%04u",
                i
            );
            const auto image = cv::imread(base + id + ".jpg");
            const auto input = models.prepare({image, i, 0});
            const auto results = models.infer(input);
            const auto& a = results[0].result;
            const auto& b = results[1].result;
            const auto& gpu = results.at(3).result;
            const auto& pre = results.at(4).result;
            const auto& mixed = results.at(5).result;
            if (mixed.detections.size() != a.detections.size()) {
                throw std::runtime_error("GPU NMS with CPU affine count mismatch");
            }
            if (pre.detections.size() != a.detections.size()) {
                throw std::runtime_error("Shared BGR count mismatch");
            }
            const auto& people = results[2].result.detections;
            // 串并行必须输出相同的业务结果，调度状态则分别检查。
            for (const auto* key : {"person_count", "hand_count", "pose_batches"}) {
                if (a.counts.at(key) != b.counts.at(key) || a.counts.at(key) != gpu.counts.at(key)) {
                    throw std::runtime_error("Result count mismatch: " + id + " " + key);
                }
            }
            for (const auto* result : {&a, &b, &gpu}) {
                const auto& times = result->timingsMs;
                const double delta = times.at("yolo_end") - times.at("hand_end");
                if (result->counts.at("yolo_last") != (delta > 0) ||
                    times.at("branch_gap") != std::abs(delta) ||
                    (!result->counts.at("join_pending") && times.at("join_wait") != 0)) {
                    throw std::runtime_error("Invalid branch timing: " + id);
                }
            }
            if (a.counts.at("join_pending") || a.counts.at("yolo_last") ||
                a.detections.size() != gpu.detections.size() ||
                a.detections.size() != b.detections.size() || a.counts.at("person_count") != people.size()) {
                throw std::runtime_error("Count mismatch: " + id);
            }
            for (std::size_t j = 0; j < a.detections.size(); ++j) {
                checkEqual(
                    a.detections[j],
                    b.detections[j]
                );
                checkEqual(
                    a.detections[j],
                    gpu.detections[j]
                );
                checkEqual(
                    a.detections[j],
                    pre.detections[j]
                );
                checkEqual(
                    a.detections[j],
                    mixed.detections[j]
                );
                if (j < people.size()) {
                    checkEqual(
                        a.detections[j],
                        people[j]
                    );
                }
            }
            // 最近邻复制为 2×2 像素块，转置后模拟相机输入，面积缩放应无损还原。
            cv::Mat expanded;
            cv::resize(
                image,
                expanded,
                cv::Size{720, 1280},
                0,
                0,
                cv::INTER_NEAREST
            );
            cv::Mat source;
            cv::transpose(
                expanded,
                source
            );
            const auto cameraInput = cameraModels.prepare({source, i, 0});
            const auto mapped = cameraModels.infer(cameraInput);
            const auto& actual = mapped.at(0).result.detections;
            if (actual.size() != a.detections.size()) {
                throw std::runtime_error("Camera count mismatch: " + id);
            }
            for (std::size_t j = 0; j < actual.size(); ++j) {
                auto expected = a.detections[j];
                const auto box = expected.box;
                expected.box = {box.y * 2, box.x * 2, box.height * 2, box.width * 2};
                for (auto& point : expected.points) {
                    const auto p = point.position;
                    point.position = {p.y * 2, p.x * 2};
                }
                checkEqual(
                    expected,
                    actual[j]
                );
            }
            hands += checkHands(
                id,
                a,
                people.size()
            );
        }
        const cv::Mat blank(
            640,
            360,
            CV_8UC3,
            cv::Scalar::all(114)
        );
        const auto empty = models.infer(models.prepare({blank, 47, 0}));
        for (std::size_t i : {0, 1, 3, 4, 5}) {
            const auto& result = empty[i].result;
            if (result.counts.at("hand_count")) {
                throw std::runtime_error("Fixture produced hand detections: " +
                    std::to_string(result.counts.at("hand_count")));
            }
            if (result.counts.at("pose_batches") ||
                result.timingsMs.at("rtmpose") != 0 || result.timingsMs.at("roi_prepare") != 0) {
                throw std::runtime_error("Empty frame ran pose");
            }
        }
        // 将模型在纯黑图上的响应与调度行为分开记录。
        const cv::Mat black = cv::Mat::zeros(
            640,
            360,
            CV_8UC3
        );
        const auto blackResults = models.infer(models.prepare({black, 48, 0}));
        std::cout << "Black frame hands: " << blackResults[0].result.counts.at("hand_count") << '\n';

        // 注入固定手框，覆盖开发集不一定出现的批次和跨批次切换。
        auto fixed = shared;
        fixed.poseFixedBatches = true;
        auto stages = makePersonHands(fixed);
        auto graphs = makePersonHands(cuda);
        auto reference = makePersonHands(serial);
        cv::Mat textured = blank.clone();
        cv::randu(
            textured,
            0,
            256
        );
        const auto prepared = stages->prepare({textured, 49, 0});
        for (std::size_t count : {0, 3, 4, 5, 2, 1, 4, 0}) {
            ModelResult result;
            result.counts["person_count"] = 0;
            for (std::size_t j = 0; j < count; ++j) {
                const cv::Rect2f box{float(50 * j), 10, 80, 90};
                result.detections.push_back({box, 0, 1, "hand"});
            }
            auto graphResult = result;
            graphs->runDependentStages(
                *prepared,
                graphResult
            );
            auto expected = result;
            reference->runDependentStages(
                *prepared,
                expected
            );
            stages->runDependentStages(
                *prepared,
                result
            );
            if (result.counts.at("pose_batches") != (count + 3) / 4 ||
                result.counts.at("hand_count") != count) {
                throw std::runtime_error("Wrong number of pose batches");
            }
            for (std::size_t index = 0; index < count; ++index) {
                const auto& hand = result.detections.at(index);
                checkEqual(
                    hand,
                    expected.detections.at(index)
                );
                checkEqual(
                    hand,
                    graphResult.detections.at(index)
                );
                if (hand.points.size() != 21 || hand.edges.size() != 20) {
                    throw std::runtime_error("Missing pose output");
                }
            }
        }
        std::cout << "PASS: 46 frames, " << hands << " hands, " << hands * 21 << " points\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
