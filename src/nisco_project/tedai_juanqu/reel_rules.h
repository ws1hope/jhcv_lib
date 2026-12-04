#pragma once

#include "reel_types.h"

#include <vector>

namespace JHDeepCore {
namespace Pipeline {

// 射线法判断点是否在多边形内（旧版 isPointInPolygon 等价）
bool isPointInPolygon(const ReelPointD &point, const std::vector<ReelPointD> &polygon);

// 排序比较器（旧版 myRect_cmp_* 等价）
bool reelRectCmpXUp(const ReelRect &a, const ReelRect &b);
bool reelRectCmpYUp(const ReelRect &a, const ReelRect &b);
bool reelRectCmpYDown(const ReelRect &a, const ReelRect &b);

} // namespace Pipeline
} // namespace JHDeepCore
