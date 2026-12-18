// 同帧并发检测专用的常驻线程。消费端串行提交，每次只允许一个未收取的结果。
#pragma once
#include "edge/video/model.hpp"
#include "include/nvtx_range.hpp"
#include <chrono>
#include <condition_variable>
#include <future>
#include <mutex>
#include <thread>

namespace scene {
class DetectorWorker {
    using Result = edge::video::ModelResult;
    using Task = std::packaged_task<Result()>;

public:
    DetectorWorker() : thread_([this] { run(); }) {}

    ~DetectorWorker() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        changed_.notify_one();
        thread_.join();
    }

    // 借用当前帧直到两个分支都结束。主线程异常时也必须等待后台分支。
    template<class Background, class Foreground>
    Result execute(
        Background background,
        Foreground foreground
    ) {
        std::future<Result> result;
        {
            const NvtxRange dispatch("YOLO Dispatch");
            std::lock_guard<std::mutex> lock(mutex_);
            pending_ = Task(std::move(background));
            result = pending_.get_future();
            changed_.notify_one();
        }
        try {
            foreground();
        } catch (...) {
            result.wait();
            throw;
        }
        const NvtxRange join("YOLO Join");
        // 先检查就绪状态，单独计时等待，避免把已完成结果的移动和封装算成阻塞。
        const bool pending = result.wait_for(std::chrono::seconds(0)) != std::future_status::ready;
        double waitMs = 0;
        if (pending) {
            const auto begin = std::chrono::steady_clock::now();
            result.wait();
            const auto end = std::chrono::steady_clock::now();
            waitMs = std::chrono::duration<double, std::milli>(end - begin).count();
        }
        auto value = result.get();
        value.timingsMs["join_wait"] = waitMs;
        value.counts["join_pending"] = pending;
        return value;
    }

private:
    void run() {
        for (;;) {
            Task task;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                changed_.wait(
                    lock,
                    [this] { return stopping_ || pending_.valid(); }
                );
                if (stopping_) {
                    return;
                }
                task = std::move(pending_);
            }
            // packaged_task 将异常交给消费线程，后续帧仍可使用本线程。
            task();
        }
    }

    std::mutex mutex_;
    std::condition_variable changed_;
    Task pending_;
    bool stopping_ = false;
    std::thread thread_;
};
}
