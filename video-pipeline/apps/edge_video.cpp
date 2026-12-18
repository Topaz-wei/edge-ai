// 视频应用按构建选项注册单模型和同帧组合。
#include "edge/video/pipeline.hpp"
#include "include/yolo_video_model.hpp"
#include <iostream>

#ifdef EDGE_PERSON_HANDS
std::unique_ptr<edge::video::IModel> makePersonHands(const edge::video::ModelConfig&);
#endif

int main(
    int argc,
    char** argv
) {
    try {
        if (argc != 2) {
            throw std::runtime_error("Usage: edge_video CONFIG.yaml");
        }
        edge::video::ModelRegistry registry{{"yolo", makeYoloModel}};
#ifdef EDGE_PERSON_HANDS
        registry["person_hands"] = makePersonHands;
        registry["person_hand_boxes"] = makePersonHands;
#endif
        return edge::video::runVideo(
            edge::video::loadConfig(argv[1]),
            registry
        );
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << '\n';
        return 1;
    }
}
