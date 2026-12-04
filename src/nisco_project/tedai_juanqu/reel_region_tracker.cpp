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

// 入口链逐帧推进（多链：每个卷一条链、各自盖戳）。
//  位置池（区域框记 inside、出界框记 outside，一个框的中心只落在一侧）：
//   - cross 模式：只留中心落在 qishi 半径圈内的框；
//   - appear 模式：全部框（区域内出现即报，不限位置）。
//  1. 链与池一对一就近配对（距离 < match_radius_px）；"上一帧有检出"
//     的链（missed==0）优先挑，陈旧链不抢新出现的位置；
//  2. 配上：链未盖戳且位置在区域内 -> 报 enter 并盖该链的戳；
//  3. 没配上的链：missed++，连续超过 max_missed 次没检出才断链释放；
//  4. 配对后剩余的位置 -> 新建链；起点在区域内 -> 立即报（cross 用
//     rule=circle，appear 用 rule=appear），起点在区域外 -> 滚进来时再报。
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

    // 单区域入口圈最多同时跟踪的卷数（实际远小于此，防御性上限）
    const size_t kMaxChains = 8;
    // 新建链时，与本次已配上的位置过近（疑似同一卷的重复检测）则跳过，
    // 防止同一卷两个重叠框各建一链而重复报 enter。
    const double kDupGuardPx = 40.0;
    const double kDupGuardR2 = kDupGuardPx * kDupGuardPx;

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

        if (debug) {
            debug->has_event = true;
            debug->box = box;
            debug->rule = rule;
            double dx = (double)box.x - (double)gate.qishi.x;
            double dy = (double)box.y - (double)gate.qishi.y;
            debug->distance = std::sqrt(dx * dx + dy * dy);
            debug->event_id = ev.event_id;
            debug->entered.push_back(box);
            debug->entered_ids.push_back(ev.event_id);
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

    std::vector<EntryChain> &chains = st.chains;

    if (pool.empty()) {
        // 漏检容忍：圈内没检出可能是漏检一帧，链保持原位、盖戳不变；
        // 连续超过 max_missed 次没检出才断链释放
        for (auto it = chains.begin(); it != chains.end();) {
            it->missed++;
            if (it->missed > config_.max_missed) {
                it = chains.erase(it);
            } else {
                ++it;
            }
        }
        return;
    }

    // 候选对：链 <-> 池位置（距离 < match_radius_px）
    struct Cand {
        double d2;
        int chain;
        int pool;
        int stale;  // 0=上一帧有检出（优先），1=陈旧链
        int missed;
    };
    std::vector<Cand> cands;
    cands.reserve(chains.size() * pool.size());
    for (size_t c = 0; c < chains.size(); c++) {
        for (size_t p = 0; p < pool.size(); p++) {
            double d2 = rectCenterDistanceSq(chains[c].last, pool[p].box);
            if (d2 <= match_r2) {
                Cand cand;
                cand.d2 = d2;
                cand.chain = (int)c;
                cand.pool = (int)p;
                cand.stale = chains[c].missed == 0 ? 0 : 1;
                cand.missed = chains[c].missed;
                cands.push_back(cand);
            }
        }
    }
    std::sort(cands.begin(), cands.end(), [](const Cand &a, const Cand &b) {
        if (a.stale != b.stale) return a.stale < b.stale;
        if (a.missed != b.missed) return a.missed < b.missed;
        return a.d2 < b.d2;
    });

    std::vector<char> chain_matched(chains.size(), 0);
    std::vector<char> pool_used(pool.size(), 0);
    for (const auto &cand : cands) {
        if (chain_matched[cand.chain] || pool_used[cand.pool]) continue;
        EntryChain &chain = chains[cand.chain];
        const PoolEntry &cur = pool[cand.pool];
        const ReelRect prev_box = chain.last;

        chain_matched[cand.chain] = 1;
        pool_used[cand.pool] = 1;
        chain.missed = 0;

        // 统一判定：位置被管线归入区域内（区域框）且该链未盖戳 -> 报
        if (!chain.fired && cur.inside) {
            fireEnter(cur.box, &prev_box,
                      appear ? ReelEnterDebug::RULE_APPEAR
                             : ReelEnterDebug::RULE_CROSS);
            chain.fired = true;
        }
        chain.last = cur.box;
    }

    // 没配上的链：漏检累计，超限断链释放
    {
        std::vector<EntryChain> next_chains;
        next_chains.reserve(chains.size() + pool.size());
        for (size_t c = 0; c < chains.size(); c++) {
            if (chain_matched[c]) {
                next_chains.push_back(chains[c]);
            } else {
                EntryChain chain = chains[c];
                chain.missed++;
                if (chain.missed <= config_.max_missed)
                    next_chains.push_back(chain);
            }
        }
        chains.swap(next_chains);
    }

    // 配对后剩余的位置 -> 新建链（每卷一条，各盖各的戳）
    for (size_t p = 0; p < pool.size(); p++) {
        if (pool_used[p]) continue;
        if (chains.size() >= kMaxChains) break;
        // 与任何现有链的当前位置过近 -> 疑似同一卷的重复检测，跳过
        // （防止同一卷两个重叠框各建一链而重复报 enter）
        bool near_chain = false;
        for (const auto &ch : chains) {
            if (rectCenterDistanceSq(ch.last, pool[p].box) <= kDupGuardR2) {
                near_chain = true;
                break;
            }
        }
        if (near_chain) continue;

        EntryChain chain;
        chain.fired = false;
        chain.missed = 0;
        chain.last = pool[p].box;
        if (pool[p].inside) {
            // 起点已在区域内：cross=圈内首次检出兜底（检测滞后），
            // appear=区域内出现卷即报
            fireEnter(pool[p].box, nullptr,
                      appear ? ReelEnterDebug::RULE_APPEAR
                             : ReelEnterDebug::RULE_CIRCLE);
            chain.fired = true;
        }
        chains.push_back(chain);
    }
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
