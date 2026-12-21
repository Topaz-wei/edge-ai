// H5.10.5 独立测量 MJPG 采集出队、解码和归还缓冲的时间，不保存画面或加载模型。
#include <opencv2/imgcodecs.hpp>
#include <linux/videodev2.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <poll.h>
#include <unistd.h>
#include <array>
#include <cerrno>
#include <cstring>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace {
constexpr unsigned maxBuffers = 2;
constexpr auto type = V4L2_BUF_TYPE_VIDEO_CAPTURE;

double nowMs() {
    timespec ts{};
    if (clock_gettime(
        CLOCK_MONOTONIC,
        &ts
    ) < 0) {
        throw std::runtime_error("CLOCK_MONOTONIC failed");
    }
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

void control(
    int fd,
    unsigned long request,
    void* argument
) {
    int result;
    do {
        result = ioctl(
            fd,
            request,
            argument
        );
    } while (result < 0 && errno == EINTR);
    if (result < 0) {
        throw std::system_error(
            errno,
            std::generic_category(),
            "V4L2 ioctl " + std::to_string(request)
        );
    }
}

struct Mapping {
    void* address = MAP_FAILED;
    unsigned length = 0;

    ~Mapping() {
        if (address != MAP_FAILED) {
            munmap(
                address,
                length
            );
        }
    }
};

struct Sample {
    unsigned sequence;
    unsigned flags;
    unsigned bytes;
    double timestamp;
    double start;
    double ready;
    double dequeued;
    double copied;
    double decoded;
    double queued;
};

class Camera {
public:
    explicit Camera(const char* path) {
        fd_ = open(
            path,
            O_RDWR | O_NONBLOCK | O_CLOEXEC
        );
        if (fd_ < 0) {
            throw std::system_error(
                errno,
                std::generic_category(),
                path
            );
        }
    }
    Camera(const Camera&) = delete;
    Camera& operator=(const Camera&) = delete;
    ~Camera() {
        if (streaming_) {
            auto capture = type;
            ioctl(
                fd_,
                VIDIOC_STREAMOFF,
                &capture
            );
        }
        close(fd_);
    }

    void start(unsigned bufferCount) {
        // 沿用部署运行后实际协商的格式，避免独立探针修改相机设置。
        v4l2_format format{};
        format.type = type;
        control(
            fd_,
            VIDIOC_G_FMT,
            &format
        );
        v4l2_streamparm params{};
        params.type = type;
        control(
            fd_,
            VIDIOC_G_PARM,
            &params
        );
        const auto& pix = format.fmt.pix;
        const auto period = params.parm.capture.timeperframe;
        if (pix.width != 1280 || pix.height != 720 || pix.pixelformat != V4L2_PIX_FMT_MJPEG ||
            !period.numerator || period.denominator != 30 * period.numerator) {
            throw std::runtime_error("Expected MJPG 1280x720 at 30 FPS");
        }
        scratch_.resize(pix.sizeimage);
        v4l2_requestbuffers request{};
        request.type = type;
        request.memory = V4L2_MEMORY_MMAP;
        request.count = bufferCount;
        control(
            fd_,
            VIDIOC_REQBUFS,
            &request
        );
        if (request.count != bufferCount) {
            throw std::runtime_error("Unexpected V4L2 buffer count");
        }
        for (unsigned i = 0; i < bufferCount; ++i) {
            v4l2_buffer buffer{};
            buffer.type = type;
            buffer.memory = request.memory;
            buffer.index = i;
            control(
                fd_,
                VIDIOC_QUERYBUF,
                &buffer
            );
            auto& slot = slots_[i];
            slot.length = buffer.length;
            slot.address = mmap(
                nullptr,
                slot.length,
                PROT_READ | PROT_WRITE,
                MAP_SHARED,
                fd_,
                buffer.m.offset
            );
            if (slot.address == MAP_FAILED) {
                throw std::runtime_error("Cannot map V4L2 buffer");
            }
            control(
                fd_,
                VIDIOC_QBUF,
                &buffer
            );
        }
        std::cerr << "MJPG 1280x720 30 FPS buffers=" << request.count << '\n';
        auto capture = type;
        control(
            fd_,
            VIDIOC_STREAMON,
            &capture
        );
        streaming_ = true;
    }

    Sample read(const std::string& mode) {
        Sample sample{};
        pollfd event{fd_, POLLIN, 0};
        sample.start = nowMs();
        int status;
        do {
            status = poll(
                &event,
                1,
                3000
            );
        } while (status < 0 && errno == EINTR);
        sample.ready = nowMs();
        if (status != 1 || !(event.revents & POLLIN)) {
            throw std::runtime_error("Camera poll failed or timed out");
        }
        v4l2_buffer buffer{};
        buffer.type = type;
        buffer.memory = V4L2_MEMORY_MMAP;
        control(
            fd_,
            VIDIOC_DQBUF,
            &buffer
        );
        sample.dequeued = nowMs();
        sample.sequence = buffer.sequence;
        sample.bytes = buffer.bytesused;
        sample.flags = buffer.flags;
        sample.timestamp = buffer.timestamp.tv_sec * 1000.0 + buffer.timestamp.tv_usec / 1000.0;
        if ((buffer.flags & V4L2_BUF_FLAG_TIMESTAMP_MASK) != V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC ||
            (buffer.flags & V4L2_BUF_FLAG_ERROR) || !sample.bytes || sample.bytes > scratch_.size() ||
            sample.bytes > slots_.at(buffer.index).length) {
            throw std::runtime_error("Invalid MJPG buffer or timestamp flags " + std::to_string(buffer.flags));
        }
        // copy 模式只在主机私有副本上解码，QBUF 后绝不再访问驱动缓冲。
        auto* payload = static_cast<unsigned char*>(slots_[buffer.index].address);
        if (mode == "copy") {
            std::memcpy(
                scratch_.data(),
                payload,
                sample.bytes
            );
            payload = scratch_.data();
            sample.copied = nowMs();
        }
        if (mode == "decode") {
            decode(
                payload,
                sample.bytes
            );
            sample.decoded = nowMs();
        }
        control(
            fd_,
            VIDIOC_QBUF,
            &buffer
        );
        sample.queued = nowMs();
        if (mode == "copy") {
            decode(
                payload,
                sample.bytes
            );
            sample.decoded = nowMs();
        }
        return sample;
    }

private:
    static void decode(
        unsigned char* data,
        unsigned bytes
    ) {
        cv::Mat compressed(
            1,
            static_cast<int>(bytes),
            CV_8U,
            data
        );
        const auto image = cv::imdecode(
            compressed,
            cv::IMREAD_COLOR
        );
        if (image.cols != 1280 || image.rows != 720) {
            throw std::runtime_error("Invalid decoded frame");
        }
    }

    int fd_ = -1;
    bool streaming_ = false;
    std::array<Mapping, maxBuffers> slots_;
    std::vector<unsigned char> scratch_;
};
}

int main(
    int argc,
    char** argv
) {
    try {
        if (argc != 4 && argc != 5) {
            throw std::runtime_error("Usage: benchmark_v4l2 DEVICE FRAMES raw|decode|copy [BUFFERS]");
        }
        const int buffers = argc == 5 ? std::stoi(argv[4]) : maxBuffers;
        if (buffers < 1 || static_cast<unsigned>(buffers) > maxBuffers) {
            throw std::runtime_error("Expected one or two buffers");
        }
        const int count = std::stoi(argv[2]);
        const std::string mode = argv[3];
        if (count <= 0 || (mode != "raw" && mode != "decode" && mode != "copy")) {
            throw std::runtime_error("Invalid sample count or mode");
        }
        std::vector<Sample> samples(count);
        {
            Camera camera(argv[1]);
            camera.start(buffers);
            for (auto& sample : samples) {
                sample = camera.read(mode);
            }
        }
        std::cout << "sequence,flags,bytes,timestamp,start,ready,dequeued,copied,decoded,queued\n";
        std::cout << std::fixed << std::setprecision(6);
        for (const auto& s : samples) {
            std::cout << s.sequence << ',' << s.flags << ',' << s.bytes << ',' << s.timestamp
                      << ',' << s.start << ',' << s.ready << ',' << s.dequeued << ',' << s.copied
                      << ',' << s.decoded << ',' << s.queued << '\n';
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
