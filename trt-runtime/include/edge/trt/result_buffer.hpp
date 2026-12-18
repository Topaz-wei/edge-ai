// 为异步回传提供固定地址的主机缓冲。所有者必须在释放或读取前同步对应流。
#pragma once
#include "edge/trt/tensor_io.hpp"
#include <memory>
#include <new>
#include <type_traits>

namespace edge::trt {
template<class T>
struct ResultDeleter {
    bool pinned;

    void operator()(T* data) const noexcept {
        if (pinned) {
            data->~T();
            cudaFreeHost(data);
        } else {
            delete data;
        }
    }
};

template<class T>
using ResultBuffer = std::unique_ptr<T, ResultDeleter<T>>;

template<class T>
ResultBuffer<T> makeResultBuffer(bool pinned) {
    static_assert(std::is_trivial_v<T>);
    if (!pinned) {
        return ResultBuffer<T>(
            new T,
            ResultDeleter<T>{false}
        );
    }
    void* storage = nullptr;
    checkCuda(
        cudaMallocHost(
            &storage,
            sizeof(T)
        ),
        "allocate pinned result buffer"
    );
    return ResultBuffer<T>(
        ::new (storage) T,
        ResultDeleter<T>{true}
    );
}
}
