// 验证工作线程复用、双分支异常传播以及失败后仍能处理下一帧。
#include "../apps/detector_worker.hpp"
#include <atomic>
#include <chrono>
#include <stdexcept>
#include <string>

using edge::video::ModelResult;

int main() {
    scene::DetectorWorker worker;
    std::thread::id background;
    const auto mainThread = std::this_thread::get_id();
    auto checkThread = [&] {
        const auto current = std::this_thread::get_id();
        if (background == std::thread::id{}) {
            background = current;
        }
        if (current == mainThread || current != background) {
            throw std::runtime_error("Worker changed");
        }
        return ModelResult{};
    };
    worker.execute(
        checkThread,
        [] {}
    );

    std::atomic<bool> finished{false};
    try {
        worker.execute(
            [&] {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                finished = true;
                return checkThread();
            },
            [] { throw std::runtime_error("foreground"); }
        );
        return 1;
    } catch (const std::runtime_error& error) {
        if (!finished || std::string(error.what()) != "foreground") {
            return 1;
        }
    }

    try {
        worker.execute(
            []() -> ModelResult { throw std::runtime_error("background"); },
            [] {}
        );
        return 1;
    } catch (const std::runtime_error& error) {
        if (std::string(error.what()) != "background") {
            return 1;
        }
    }
    worker.execute(
        checkThread,
        [] {}
    );
}
