#include "reel_rules.h"

#include <cmath>

namespace JHDeepCore {
namespace Pipeline {

bool isPointInPolygon(const ReelPointD &point, const std::vector<ReelPointD> &polygon)
{
    int n = static_cast<int>(polygon.size());
    bool inside = false;
    for (int i = 0, j = n - 1; i < n; j = i++) {
        const ReelPointD &p1 = polygon[i];
        const ReelPointD &p2 = polygon[j];
        if ((p1.y > point.y) != (p2.y > point.y)) {
            double intersect_x =
                (point.y - p1.y) * (p2.x - p1.x) / (p2.y - p1.y) + p1.x;
            if (point.x <= intersect_x) {
                inside = !inside;
            }
        }
    }
    return inside;
}

bool reelRectCmpXUp(const ReelRect &a, const ReelRect &b) { return a.x < b.x; }
bool reelRectCmpYUp(const ReelRect &a, const ReelRect &b) { return a.y < b.y; }
bool reelRectCmpYDown(const ReelRect &a, const ReelRect &b) { return a.y > b.y; }

} // namespace Pipeline
} // namespace JHDeepCore