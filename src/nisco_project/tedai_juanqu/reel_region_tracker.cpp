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

void ReelRegionTracker::update(int camera_id, const std::string &roi_id,
                               int liuzhi_id, const std::vector<ReelRect> &boxes,
                               const ReelEventGate &gate, long long now_ms,
                               std::vector<ReelEnterEvent> *events,
                               ReelEnterDebug *debug,
                               const std::vector<ReelRect> &raw_boxes,
                               const std::string &entry_mode,
                               int entry_radius_px)
{
    if (debug) {
        *debug = ReelEnterDebug();
        debug->gate = gate;
    }
    if (!config_.enable) return;

    State &st = states_[std::make_pair(camera_id, liuzhi_id)];
    st.seq++;

    // 首次参与 / 长时间未参与：只重建 leave 轨迹，不发 leave 事件。
    // enter 链与断档无关（按位置就近配对），在函数尾部统一推进。
    bool baseline = (st.last_ms == 0) ||
                    (now_ms - st.last_ms > (long long)config_.track_timeout_ms);
    st.last_ms = now_ms;

    if (baseline) {
        st.tracks.clear();
        st.left_reported.clear();
        for (const auto &box : boxes) {
            st.tracks.push_back(Track{box, 0});
        }
        if (debug) {
            debug->baseline = true;
            debug->tracked_count = (int)boxes.size();
        }
    } else {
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

        // 2) 淘汰过期的"最近 leave 位置"缓存
        st.left_reported.erase(
            std::remove_if(st.left_reported.begin(), st.left_reported.end(),
                           [&](const Reported &r) {
                               return st.seq - r.seq > config_.dedup_frames;
                           }),
            st.left_reported.end());

        // 3) 未匹配的区域框建轨迹；但落在最近 leave 位置附近的框不建轨迹：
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

    // 4) enter 判定：入口圈轨迹跨线（基线帧同样推进，链按位置配对、与断档无关）
    updateEntryChain(camera_id, roi_id, liuzhi_id, boxes, raw_boxes, gate,
                     entry_mode, entry_radius_px, st, events, debug);
}

// 入口链逐帧推进。
//  位置池（区域框记 inside、出界框记 outside，一个框的中心只落在一侧）：
//   - cross 模式：只留中心落在 qishi 半径圈内的框（线段两端在圈内由池保证）；
//   - appear 模式：全部框（区域内出现即报，不限位置）。
//  链活着时与池就近配对：
//   - 配上：位置被管线归入区域内（区域框）且链未盖戳 -> 报 1 条 enter 并盖
//     "已报"戳（cross/appear 同一规则，池范围不同）；
//   - 没配上：链结束、戳取消（圈内无检测按漏检容忍 max_missed 处理）。
//  链不活着时取池内位置作新轨迹起点：
//   - cross：取离 qishi 最近的；起点在区域内（检测滞后兜底）-> 立即报
//     （rule=circle），起点在区域外则等滚进区域内再报（rule=cross）；
//   - appear：起点在区域内 -> 立即报（rule=appear），在区域外则滚进来时再报。
void ReelRegionTracker::updateEntryChain(
    int camera_id, const std::string &roi_id, int liuzhi_id,
    const std::vector<ReelRect> &boxes, const std::vector<ReelRect> &raw_boxes,
    const ReelEventGate &gate, const std::string &entry_mode,
    int entry_radius_px, State &st, std::vector<ReelEnterEvent> *events,
    ReelEnterDebug *debug)
{
    const bool appear = (entry_mode == "appear");
    if (!appear && !gate.has_axis) return;

    // 未传相机专属半径（<=0）时回退到全局默认
    const int radius =
        entry_radius_px > 0 ? entry_radius_px : config_.entry_radius_px;
    if (!appear && radius <= 0) return;

    const double match_r2 =
        (double)config_.match_radius_px * (double)config_.match_radius_px;

    struct PoolEntry {
        ReelRect box;
        bool inside;  // 中心是否在区域内（区域框=true，出界框=false）
    };
    std::vector<PoolEntry> pool;
    pool.reserve(boxes.size() + raw_boxes.size());
    if (appear) {
        for (const auto &b : boxes) pool.push_back({b, true});
        for (const auto &b : raw_boxes) pool.push_back({b, false});
    } else {
        const double r2 = (double)radius * (double)radius;
        const ReelRect qishi_box{gate.qishi.x, gate.qishi.y, 0, 0};
        for (const auto &b : boxes) {
            if (rectCenterDistanceSq(b, qishi_box) <= r2)
                pool.push_back({b, true});
        }
        for (const auto &b : raw_boxes) {
            if (rectCenterDistanceSq(b, qishi_box) <= r2)
                pool.push_back({b, false});
        }
    }

    EntryChain &chain = st.entry;

    if (pool.empty()) {
        // 漏检容忍：圈内没检出可能是漏检一帧，链保持原位、盖戳不变；
        // 连续 max_missed 次没检出才断链释放（防止圈内偶发漏检导致重复报）
        if (chain.alive) {
            chain.missed++;
            if (chain.missed > config_.max_missed) {
                chain.alive = false;
                chain.fired = false;
            }
        }
        return;
    }

    // 触发一条 enter（prev 非空时附带运动线段调试信息）
    auto fireEnter = [&](const ReelRect &box, const ReelRect *prev_box,
                         ReelEnterDebug::Rule rule) {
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
        chain.fired = true;

        if (debug) {
            debug->has_event = true;
            debug->box = box;
            debug->rule = rule;
            double dx = (double)box.x - (double)gate.qishi.x;
            double dy = (double)box.y - (double)gate.qishi.y;
            debug->distance = std::sqrt(dx * dx + dy * dy);
            debug->event_id = ev.event_id;
            if (prev_box) {
                ReelMotionSeg seg;
                seg.from.x = prev_box->x;
                seg.from.y = prev_box->y;
                seg.to.x = box.x;
                seg.to.y = box.y;
                seg.crossed = false;
                debug->motion.push_back(seg);
            }
        }
    };

    if (chain.alive) {
        // 与链位置就近配对
        int best = -1;
        double best_d2 = match_r2;
        for (size_t i = 0; i < pool.size(); i++) {
            double d2 = rectCenterDistanceSq(chain.last, pool[i].box);
            if (d2 <= best_d2) {
                best_d2 = d2;
                best = (int)i;
            }
        }
        if (best >= 0) {
            const ReelRect prev_box = chain.last;
            const PoolEntry &cur = pool[best];
            chain.missed = 0;

            // 统一判定：位置被管线归入区域内（区域框）且链未盖戳 -> 报。
            // cross 模式池已按 qishi 圈过滤（两端都在圈内由池保证），
            // 不再做边界侧别/方向判定（与管线的内外判定保持一致）。
            if (!chain.fired && cur.inside) {
                fireEnter(cur.box, &prev_box,
                          appear ? ReelEnterDebug::RULE_APPEAR
                                 : ReelEnterDebug::RULE_CROSS);
            }

            // 链推进到本帧位置
            chain.last = cur.box;
            return;
        }
        // 池里有位置但都配不上：原卷已不在（出现的是别处的新卷），立即断链
        chain.alive = false;
        chain.fired = false;
    }

    // 新轨迹起点
    int best = -1;
    if (appear) {
        // 优先取区域内的位置（起点在内 -> 立即报；起点在外 -> 滚进来时再报）
        for (size_t i = 0; i < pool.size(); i++) {
            if (pool[i].inside) {
                best = (int)i;
                break;
            }
        }
        if (best < 0) best = 0;
    } else {
        double best_d2 = 0.0;
        const ReelRect qishi_box{gate.qishi.x, gate.qishi.y, 0, 0};
        for (size_t i = 0; i < pool.size(); i++) {
            double d2 = rectCenterDistanceSq(pool[i].box, qishi_box);
            if (best < 0 || d2 < best_d2) {
                best = (int)i;
                best_d2 = d2;
            }
        }
    }
    chain.alive = true;
    chain.missed = 0;
    chain.fired = false;
    // 新轨迹起点已在区域内（管线判定）：cross=圈内首次检出兜底（检测滞后，
    // 首帧漏检、检出时卷已滚过边界）；appear=区域内出现卷即报。
    // 起点在区域外（滚近/交接途中）则等位置进入区域内再报。
    if (pool[best].inside) {
        fireEnter(pool[best].box, nullptr,
                  appear ? ReelEnterDebug::RULE_APPEAR
                         : ReelEnterDebug::RULE_CIRCLE);
    }
    chain.last = pool[best].box;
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
        std::memcpy(bytes, &b, sizeof(b));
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
