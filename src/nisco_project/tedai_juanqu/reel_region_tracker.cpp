#include "reel_region_tracker.h"

#include "reel_rules.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <random>

namespace JHDeepCore {
namespace Pipeline {

namespace {

double rectCenterDistanceSq(const ReelRect &a, const ReelRect &b)
{
    double dx = (double)a.x - (double)b.x;
    double dy = (double)a.y - (double)b.y;
    return dx * dx + dy * dy;
}

// 线段相交测试：p1->p2 与 p3->p4 是否有交点（含端点接触/共线重叠）。
bool segmentsIntersect(const ReelPointD &p1, const ReelPointD &p2,
                       const ReelPointD &p3, const ReelPointD &p4)
{
    auto orient = [](const ReelPointD &a, const ReelPointD &b,
                     const ReelPointD &c) {
        const double v = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
        const double eps = 1e-9;
        if (v > eps) return 1;
        if (v < -eps) return -1;
        return 0;
    };
    auto onSegment = [](const ReelPointD &a, const ReelPointD &b,
                        const ReelPointD &c) {
        // c 与 a->b 共线时，判断 c 是否落在 [a,b] 的包围盒内
        return std::min(a.x, b.x) - 1e-9 <= c.x &&
               c.x <= std::max(a.x, b.x) + 1e-9 &&
               std::min(a.y, b.y) - 1e-9 <= c.y &&
               c.y <= std::max(a.y, b.y) + 1e-9;
    };
    const int o1 = orient(p1, p2, p3);
    const int o2 = orient(p1, p2, p4);
    const int o3 = orient(p3, p4, p1);
    const int o4 = orient(p3, p4, p2);
    if (o1 != o2 && o3 != o4) return true;
    if (o1 == 0 && onSegment(p1, p2, p3)) return true;
    if (o2 == 0 && onSegment(p1, p2, p4)) return true;
    if (o3 == 0 && onSegment(p3, p4, p1)) return true;
    if (o4 == 0 && onSegment(p3, p4, p2)) return true;
    return false;
}

// 离开判定：上一帧中心->本帧中心线段与出口感应线段有交点，且本帧中心
// 已出区域多边形（poly 为空时退化为只看跨线）。穿越方向由"当前点在区外"
// 隐含保证，无需再判侧别。
bool leavingHit(const ReelRect &prev, const ReelRect &cur,
                const ReelEventGate &gate,
                const std::vector<ReelPointD> &poly)
{
    if (!gate.has_gate) return false;
    if (isPointInPolygon({(double)cur.x, (double)cur.y}, poly)) return false;
    return segmentsIntersect({(double)prev.x, (double)prev.y},
                             {(double)cur.x, (double)cur.y},
                             {(double)gate.gate_a.x, (double)gate.gate_a.y},
                             {(double)gate.gate_b.x, (double)gate.gate_b.y});
}

} // namespace

ReelRegionTracker::ReelRegionTracker(const TedaiJuanquEventConfig &config)
    : config_(config)
{
}

void ReelRegionTracker::reset()
{
    states_.clear();
}

bool ReelRegionTracker::entryTest(const ReelRect &box, const ReelEventGate &gate,
                                  double *distance,
                                  ReelEnterDebug::Rule *rule) const
{
    if (distance) *distance = 0.0;
    if (rule) *rule = ReelEnterDebug::RULE_NONE;

    if (!gate.has_axis) {
        // 未配置起终点：退化为"新出现即进入"
        if (rule) *rule = ReelEnterDebug::RULE_FALLBACK;
        return true;
    }

    // 入口判定：只认到 qishi 的距离规则
    double dx = (double)box.x - (double)gate.qishi.x;
    double dy = (double)box.y - (double)gate.qishi.y;
    double dist = std::sqrt(dx * dx + dy * dy);
    if (distance) *distance = dist;
    if (dist < (double)config_.entry_radius_px) {
        if (rule) *rule = ReelEnterDebug::RULE_DIST;
        return true;
    }
    return false;
}

void ReelRegionTracker::update(int camera_id, const std::string &roi_id,
                               int liuzhi_id, const std::vector<ReelRect> &boxes,
                               const ReelEventGate &gate, long long now_ms,
                               std::vector<ReelEnterEvent> *events,
                               ReelEnterDebug *debug,
                               const std::vector<ReelRect> &raw_boxes)
{
    if (debug) {
        *debug = ReelEnterDebug();
        debug->gate = gate;
    }
    if (!config_.enable) return;

    State &st = states_[std::make_pair(camera_id, liuzhi_id)];
    st.seq++;

    // 首次参与 / 长时间未参与：只建立基线，不发事件
    bool baseline = (st.last_ms == 0) ||
                    (now_ms - st.last_ms > (long long)config_.track_timeout_ms);
    st.last_ms = now_ms;
    if (baseline) {
        st.tracks.clear();
        st.reported.clear();
        st.left_reported.clear();
        for (const auto &box : boxes) {
            st.tracks.push_back(Track{box, 0});
        }
        if (debug) {
            debug->baseline = true;
            debug->tracked_count = (int)boxes.size();
        }
        return;
    }

    // 1) 与上次请求的框做一对一最近邻匹配；匹配成功的做跨线离开判定。
    //    候选 = 区域框 + 出界 raw 框（两池按中心点在多边形内外互补，不重叠）：
    //    卷刚出 ROI 仍在画面内时，只有出界框能延续轨迹并触发跨线离开。
    const double match_r2 =
        (double)config_.match_radius_px * (double)config_.match_radius_px;
    // 区域多边形（leave 的"本帧中心已出区域"判定用）
    std::vector<ReelPointD> region_poly;
    region_poly.reserve(gate.contour.size());
    for (const auto &p : gate.contour) {
        region_poly.push_back({(double)p.x, (double)p.y});
    }
    // 发一条 leave 事件 + 记录位置缓存 + 触发帧红框
    auto fireLeave = [&](const ReelRect &cur_box) {
        ReelEnterEvent ev;
        ev.event_id = makeReelEventId();
        ev.type = "leave";
        ev.camera_id = camera_id;
        ev.roi_id = roi_id;
        ev.liuzhi_id = liuzhi_id;
        ev.x = cur_box.x;
        ev.y = cur_box.y;
        ev.width = cur_box.width;
        ev.height = cur_box.height;
        if (events) events->push_back(ev);
        st.left_reported.push_back(Reported{cur_box.x, cur_box.y, st.seq});
        if (debug) {
            debug->left_count++;
            debug->left_visible.push_back(cur_box);
        }
    };
    std::vector<bool> box_used(boxes.size(), false);
    std::vector<bool> raw_used(raw_boxes.size(), false);
    std::vector<Track> next_tracks;
    int matched_count = 0;
    for (auto &track : st.tracks) {
        int best = -1;      // 区域框下标
        int best_raw = -1;  // 出界 raw 框下标
        double best_d2 = match_r2;
        for (size_t i = 0; i < boxes.size(); i++) {
            if (box_used[i]) continue;
            double d2 = rectCenterDistanceSq(track.box, boxes[i]);
            if (d2 <= best_d2) {
                best_d2 = d2;
                best = (int)i;
                best_raw = -1;
            }
        }
        for (size_t i = 0; i < raw_boxes.size(); i++) {
            if (raw_used[i]) continue;
            double d2 = rectCenterDistanceSq(track.box, raw_boxes[i]);
            if (d2 <= best_d2) {
                best_d2 = d2;
                best_raw = (int)i;
                best = -1;
            }
        }
        if (best >= 0) {
            const ReelRect prev_box = track.box;
            const ReelRect &cur_box = boxes[best];

            // 离开判定：上一帧中心->本帧中心线段跨过出口感应线，且本帧
            // 中心已出区域多边形 -> 发 1 条 leave 并丢弃轨迹（每卷只发一次）。
            // 区域框的中心按构造在多边形内，生产配置下此处通常不触发；
            // contour 未配置时退化为纯跨线判定。
            bool crossed_now = leavingHit(prev_box, cur_box, gate, region_poly);
            if (crossed_now) fireLeave(cur_box);

            // 运动线段（调试可视化：上一帧->本帧中心）
            if (debug) {
                ReelMotionSeg seg;
                seg.from.x = prev_box.x;
                seg.from.y = prev_box.y;
                seg.to.x = cur_box.x;
                seg.to.y = cur_box.y;
                seg.crossed = crossed_now;
                debug->motion.push_back(seg);
            }

            box_used[best] = true;
            matched_count++;
            if (crossed_now) {
                // leave 已发，轨迹使命结束：不保留，防止串到后面的卷
                continue;
            }
            track.box = cur_box;
            track.missed = 0;
            next_tracks.push_back(track);
        } else if (best_raw >= 0) {
            // 出界框匹配：卷刚出 ROI 但仍被检测到。上一帧中心->本帧中心
            // 线段跨过出口感应线 -> 发 1 条 leave 并丢弃轨迹；未跨线按
            // 丢帧处理，轨迹保持原位，防止被出界框劫持。
            const ReelRect prev_box = track.box;
            const ReelRect &cur_box = raw_boxes[best_raw];
            raw_used[best_raw] = true;

            bool crossed_now = leavingHit(prev_box, cur_box, gate, region_poly);
            if (crossed_now) fireLeave(cur_box);

            // 运动线段（调试可视化：上一帧->本帧中心）
            if (debug) {
                ReelMotionSeg seg;
                seg.from.x = prev_box.x;
                seg.from.y = prev_box.y;
                seg.to.x = cur_box.x;
                seg.to.y = cur_box.y;
                seg.crossed = crossed_now;
                debug->motion.push_back(seg);
            }

            if (!crossed_now) {
                track.missed++;
                if (track.missed <= config_.max_missed)
                    next_tracks.push_back(track);
            }
        } else {
            // 丢帧：轨迹保持原位，连续 max_missed 次未匹配后淘汰
            track.missed++;
            if (track.missed <= config_.max_missed) next_tracks.push_back(track);
        }
    }

    if (debug) {
        debug->tracked_count = matched_count;
        debug->new_count = (int)boxes.size() - matched_count;
    }

    // 2) 淘汰过期的"已上报位置"与"最近 leave 位置"缓存
    st.reported.erase(
        std::remove_if(st.reported.begin(), st.reported.end(),
                       [&](const Reported &r) {
                           return st.seq - r.seq > config_.dedup_frames;
                       }),
        st.reported.end());
    st.left_reported.erase(
        std::remove_if(st.left_reported.begin(), st.left_reported.end(),
                       [&](const Reported &r) {
                           return st.seq - r.seq > config_.dedup_frames;
                       }),
        st.left_reported.end());

    // 3) 新卷：去重缓存过滤 + 入口判定，选离 qishi 最近的一个
    int best_new = -1;
    double best_new_distance = 0.0;
    ReelEnterDebug::Rule best_new_rule = ReelEnterDebug::RULE_NONE;
    const double dedup_r2 =
        (double)config_.entry_radius_px * (double)config_.entry_radius_px;
    for (size_t i = 0; i < boxes.size(); i++) {
        if (box_used[i]) continue;
        const ReelRect &box = boxes[i];

        bool duplicated = false;
        for (const auto &r : st.reported) {
            double dx = (double)box.x - (double)r.x;
            double dy = (double)box.y - (double)r.y;
            if (dx * dx + dy * dy <= dedup_r2) {
                duplicated = true;
                break;
            }
        }
        if (duplicated) {
            if (debug) {
                debug->dup_count++;
                debug->duplicated.push_back(box);
            }
            continue;
        }

        double distance = 0.0;
        ReelEnterDebug::Rule rule = ReelEnterDebug::RULE_NONE;
        if (!entryTest(box, gate, &distance, &rule)) {
            if (debug) debug->rejected.push_back(box);
            continue;
        }

        if (best_new < 0) {
            best_new = (int)i;
            best_new_distance = distance;
            best_new_rule = rule;
        } else if (gate.has_axis) {
            if (distance < best_new_distance) {
                best_new = (int)i;
                best_new_distance = distance;
                best_new_rule = rule;
            }
        } else if (box.y < boxes[best_new].y) {
            // 无起终点配置时回退：取 y 最小的新卷
            best_new = (int)i;
            best_new_distance = distance;
            best_new_rule = rule;
        }
    }

    // 4) enter 事件：每相机每区域每次请求最多 1 条（leave 事件在匹配阶段产生，不占此名额）
    if (best_new >= 0) {
        const ReelRect &box = boxes[best_new];
        ReelEnterEvent ev;
        ev.event_id = makeReelEventId();
        ev.type = "enter";
        ev.camera_id = camera_id;
        ev.roi_id = roi_id;
        ev.liuzhi_id = liuzhi_id;
        ev.x = box.x;
        ev.y = box.y;
        ev.width = box.width;
        ev.height = box.height;
        if (events) events->push_back(ev);
        st.reported.push_back(Reported{box.x, box.y, st.seq});

        if (debug) {
            debug->has_event = true;
            debug->box = box;
            debug->distance = best_new_distance;
            debug->rule = best_new_rule;
            debug->event_id = ev.event_id;
        }
    }

    // 5) 新出现的框纳入轨迹；但落在最近 leave 位置附近的框不建轨迹：
    //    那是刚离开的卷中心抖回区内，防止同一卷二次发 leave
    for (size_t i = 0; i < boxes.size(); i++) {
        if (box_used[i]) continue;
        const ReelRect &box = boxes[i];
        bool near_left = false;
        for (const auto &r : st.left_reported) {
            double dx = (double)box.x - (double)r.x;
            double dy = (double)box.y - (double)r.y;
            if (dx * dx + dy * dy <= match_r2) {
                near_left = true;
                break;
            }
        }
        if (near_left) {
            if (debug) {
                debug->dup_count++;
                debug->duplicated.push_back(box);
            }
            continue;
        }
        next_tracks.push_back(Track{box, 0});
    }
    st.tracks.swap(next_tracks);
}

std::string makeReelEventId()
{
    static std::mutex rng_mutex;
    static std::mt19937_64 rng([]() {
        std::random_device rd;
        return (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
    }());

    unsigned char bytes[16];
    {
        std::lock_guard<std::mutex> lock(rng_mutex);
        uint64_t a = rng();
        uint64_t b = rng();
        std::memcpy(bytes, &a, sizeof(a));
        std::memcpy(bytes + sizeof(a), &b, sizeof(b));
    }
    bytes[6] = (unsigned char)((bytes[6] & 0x0F) | 0x40);  // UUID v4
    bytes[8] = (unsigned char)((bytes[8] & 0x3F) | 0x80);  // variant

    char buf[64];
    std::snprintf(
        buf, sizeof(buf),
        "evt-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
        bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6],
        bytes[7], bytes[8], bytes[9], bytes[10], bytes[11], bytes[12],
        bytes[13], bytes[14], bytes[15]);
    return std::string(buf);
}

} // namespace Pipeline
} // namespace JHDeepCore
