// H5 离线组合入口。两个检测器独立读取同一业务帧，Pose 只按手框从原帧裁剪。
#include "edge/trt/runner.hpp"
#include "include/postprocess_raw.hpp"
#include "include/yolo_preprocess.hpp"
#include "reference.hpp"
#include "rtmpose/reference.hpp"

#include <opencv2/imgcodecs.hpp>
#include <algorithm>
#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace {
struct Hand {
    rtmpose::Region region;
    double score;
};

// 候选仅限当前帧。多人重叠时保留全部候选，不根据置信度猜驾驶员身份。
std::vector<int> candidates(
    const cv::Point2d& center,
    const std::vector<Detection>& people
) {
    std::vector<int> result;
    for (std::size_t index = 0; index < people.size(); ++index) {
        const auto& box = people[index].businessBox;
        if (box.x1 <= center.x && center.x < box.x2 && box.y1 <= center.y && center.y < box.y2) {
            result.push_back(static_cast<int>(index));
        }
    }
    return result;
}

std::vector<Hand> detectHands(
    edge::trt::Runner& detector,
    const std::vector<float>& tensor,
    const cv::Size& size
) {
    const auto output = detector.inferNamed(tensor);
    const double ratio = 320.0 / std::max(
        size.width,
        size.height
    );
    const auto boxes = rtmdet::postprocess(
        output.at("1442"),
        output.at("1415"),
        ratio
    );
    std::vector<Hand> hands;
    for (const auto& box : boxes) {
        std::array<double, 4> clipped{};
        for (int i = 0; i < 4; ++i) {
            clipped[i] = std::clamp(
                box[i],
                0.0,
                static_cast<double>(i % 2 == 0 ? size.width : size.height)
            );
        }
        if (clipped[2] > clipped[0] && clipped[3] > clipped[1]) {
            hands.push_back({rtmpose::makeRegion(clipped), box[4]});
        }
    }
    return hands;
}

void processFrame(
    const cv::Mat& frame,
    edge::trt::Runner& person,
    edge::trt::Runner& detector,
    edge::trt::Runner& pose,
    cv::FileStorage& report
) {
    // YOLO 的遮罩与填充仅作用于其专用输入，RTMDet 不依赖人框。
    const auto personInput = preprocess(frame);
    const auto handInput = rtmdet::preprocess(frame);
    const auto people = postprocess(
        person.infer(personInput),
        false
    );
    const auto hands = detectHands(
        detector,
        handInput,
        frame.size()
    );
    report << "people" << "[";
    for (const auto& personBox : people) {
        const auto& box = personBox.businessBox;
        report << "[" << box.x1 << box.y1 << box.x2 << box.y2 << personBox.confidence << "]";
    }
    report << "]" << "hands" << "[";
    // 固定 batch 1 对齐 H4.3。零手帧不执行 Pose。
    for (const auto& hand : hands) {
        const auto owners = candidates(
            hand.region.center,
            people
        );
        const auto crop = rtmpose::preprocess(
            frame,
            hand.region
        );
        const auto raw = pose.inferNamed(crop);
        const auto points = rtmpose::decode(
            raw.at("simcc_x"),
            raw.at("simcc_y"),
            {hand.region}
        );
        report << "{" << "bbox" << "[";
        for (double value : hand.region.bbox) {
            report << value;
        }
        report << "]" << "score" << hand.score << "person_candidates" << owners;
        report << "keypoints" << "[";
        for (std::size_t i = 0; i < points.size(); i += 6) {
            report << "[" << points[i + 2] << points[i + 3] << points[i + 4] << points[i + 5] << "]";
        }
        report << "]" << "}";
    }
    report << "]";
}
}

int main(
    int argc,
    char** argv
) {
    try {
        if (argc != 6) {
            throw std::runtime_error("Usage: edge_hand_pose person.engine hand.engine pose.engine cases.json output.json");
        }
        if (std::filesystem::exists(argv[5])) {
            throw std::runtime_error("Output exists");
        }
        cv::FileStorage cases(
            argv[4],
            cv::FileStorage::READ
        );
        if (!cases.isOpened() || !cases["samples"].isSeq() || cases["samples"].size() == 0) {
            throw std::runtime_error("Missing samples");
        }
        edge::trt::Runner person(argv[1]);
        edge::trt::Runner detector(argv[2]);
        edge::trt::Runner pose(argv[3]);
        pose.setInputShape(nvinfer1::Dims4{1, 3, 256, 256});
        cv::FileStorage report(
            argv[5],
            cv::FileStorage::WRITE | cv::FileStorage::FORMAT_JSON
        );
        if (!report.isOpened()) {
            throw std::runtime_error("Cannot open output");
        }
        report << "frames" << "[";
        for (const auto& sample : cases["samples"]) {
            const auto frame = cv::imread(static_cast<std::string>(sample["image"]));
            report << "{" << "id" << static_cast<std::string>(sample["id"]);
            processFrame(
                frame,
                person,
                detector,
                pose,
                report
            );
            report << "}";
        }
        report << "]" << "complete" << 1;
        report.release();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
