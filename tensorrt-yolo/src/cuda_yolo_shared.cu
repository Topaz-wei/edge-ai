// 将共享图复制到 YOLO 私有工作区，避免原地均值遮罩污染手部输入。
// 同一编译单元复用 Impl，保留 engine 元数据校验的原始预处理实现。
#include "cuda_yolo.cu"

void CudaYoloOps::copyShared(
    const unsigned char* source,
    cudaEvent_t ready
) {
    auto& p = *impl_;
    checkCuda(
        cudaStreamWaitEvent(
            p.stream,
            ready,
            0
        ),
        "wait for shared BGR"
    );
    checkCuda(
        cudaMemcpyAsync(
            p.image,
            source,
            imageBytes,
            cudaMemcpyDeviceToDevice,
            p.stream
        ),
        "copy BGR before YOLO masks"
    );
}
