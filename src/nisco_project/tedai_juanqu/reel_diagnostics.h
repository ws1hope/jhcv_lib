#pragma once

#include "reel_types.h"

#include <vector>

namespace JHDeepCore {
namespace Pipeline {

// 单个相机一次 process() 的分阶段诊断快照，用于跨帧日志归因：
// 计数变化究竟发生在 检测 / 区域判定 的哪一步。
struct ReelCameraDiagnostics {
    int camera_id = -1;
    bool det_ok = true;                    // 检测是否成功
    std::vector<ReelDetObject> raw;        // 全部原始检测框（含 prob/classid）

    std::vector<ReelRect> inside_assigned;   // 三区域判定后（排序前）
    std::vector<ReelRect> outside_assigned;
    std::vector<ReelRect> collect_assigned;

    int final_inside = 0;    // 最终输出数量（含截断后）
    int final_outside = 0;
    int final_collect = 0;
};

} // namespace Pipeline
} // namespace JHDeepCore
