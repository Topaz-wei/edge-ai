// 后处理回归：空输出、业务阈值严格大于、重复框抑制与坐标还原。
#include "reference.hpp"
#include <stdexcept>
int main() {
    const auto empty = rtmdet::postprocess({}, {}, 1.0);
    const auto result = rtmdet::postprocess(
        {0, 0, 10, 10, 0, 0, 10, 10, 20, 20, 30, 30},
        {0.9f, 0.8f, 0.3f},
        0.5
    );
    if (!empty.empty() || result.size() != 1 || result[0][2] != 20) {
        throw std::runtime_error("NMS/threshold/restore regression");
    }
}
