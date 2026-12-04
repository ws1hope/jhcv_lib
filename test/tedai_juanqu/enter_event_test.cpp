// 盘卷进入区域事件跟踪器单测（不依赖模型/HTTP）
//
// enter（入口圈轨迹跨线，新规则）：
//  E1. 区域外 -> 区域内跨过入口边 -> 1 条 enter（圈外位置来自出界框池）
//  E2. 卷停在圈内压线抖动 -> 只报 1 条（"已报"戳与停留时长无关）
//  E3. 边界压线场景（cam3 实测复现）：滚到 qishi 点上即报，不依赖跨线判定
//  E4. 跨线但两端在圈外（远离 qishi）-> 不报
//  E5. 区域中间出现（不经过入口边）-> 不报
//  E6. cross 兜底：卷首次检出已落在圈内（检测滞后）-> 报 1 条（rule=circle）
//  E7. 兜底报过之后，反向（区域内 -> 区域外）不重复报
//  E8. 卷出圈（往里走）后戳释放，下一个卷到来正常报
//  E9. 断档重建基线后同卷不重报（戳跨断档保持）
// E10. 调试字段：has_event / rule=cross / distance / 运动线段
// E11. 未配置 qishi -> 不发 enter
// E12. 事件字段：camera_id / roi_id / liuzhi_id 保持
//
// leave（出口感应线跨线，机制保持不变）：
//  L1. 跨过出口感应线 -> 1 条 leave；红框只在触发帧；抖回区内不二次发
//  L2. 在区域内往返移动（未跨线）-> 不发 leave
//  L3. 未配置感应线（has_gate=false）-> 不发 leave
//  L4. 未跨线的丢帧：轨迹保持原位，无标记无事件
//  L5. leave 之后的后续帧不再有事件/红框
//  L6. 出界框跨线 -> 1 条 leave + 触发帧红框
//  L7. 出界框未跨线 -> 不发 leave，轨迹不被劫持
//  L8. 线段跨过 gate 但本帧中心仍在区域多边形内 -> 不发 leave
//  L9. leave 后中心抖回区内再出去 -> 只发一次（leave 位置缓存）
// L10. A 卷 leave 后，正常在跟的 B 卷仍能自己发 leave
//
// A 系列：appear 模式（cam5 下卷工位）
//  A1. 区域内出现卷 -> 1 条 enter，坐标即出现位置
//  A2. 卷持续可见（长停 + 抖动）-> 仍只有 1 条
//  A3. 卷消失后新卷出现在别处 -> 再报 1 条
//  A4. 断档重建基线后同卷不重报
//  A5. 链起点在区域外（出界框）-> 不报；滚进区域内 -> 报 1 条
//  A6. appear 模式下 leave 判定不受影响
//  A7. 两卷同帧出现在区域内 -> 各报一条
//
// M 系列：多卷同时在入口圈（多链模型）
//  M1. 先入的卷已报且停留，后一卷滚入 -> 两卷各报一次
//  M2. 两个卷同时滚入（同一请求）-> 各报一条
//  M3. 同一卷的重复重叠框 -> 只报一条

#include "reel_region_tracker.h"

#include <cstdio>
#include <string>
#include <vector>

using JHDeepCore::TedaiJuanquEventConfig;
using JHDeepCore::Pipeline::ReelEnterDebug;
using JHDeepCore::Pipeline::ReelEnterEvent;
using JHDeepCore::Pipeline::ReelEventGate;
using JHDeepCore::Pipeline::ReelRect;
using JHDeepCore::Pipeline::ReelRegionTracker;
using JHDeepCore::Pipeline::makeReelEventId;

namespace {

int g_failed = 0;

void expect(bool ok, const char *name)
{
    if (ok) {
        std::printf("[PASS] %s\n", name);
    } else {
        std::printf("[FAIL] %s\n", name);
        ++g_failed;
    }
}

ReelRect makeBox(int x, int y, int w = 100, int h = 100)
{
    ReelRect r;
    r.x = x;
    r.y = y;
    r.width = w;
    r.height = h;
    return r;
}

int countType(const std::vector<ReelEnterEvent> &events, const char *type)
{
    int n = 0;
    for (const auto &ev : events) {
        if (ev.type == type) n++;
    }
    return n;
}

// 矩形区域：入口边 = 上边（qishi 在上边中点），出口边 = 下边（zhongzhi 在下边中点）
ReelEventGate makeFullGate(int qx, int qy, int zx, int zy, int half_w = 600)
{
    ReelEventGate gate;
    gate.has_axis = true;
    gate.qishi.x = qx;
    gate.qishi.y = qy;
    gate.zhongzhi.x = zx;
    gate.zhongzhi.y = zy;
    gate.has_gate = true;
    gate.gate_a.x = zx - half_w;
    gate.gate_a.y = zy;
    gate.gate_b.x = zx + half_w;
    gate.gate_b.y = zy;
    gate.has_entry_gate = true;
    gate.entry_gate_a.x = qx - half_w;
    gate.entry_gate_a.y = qy;
    gate.entry_gate_b.x = qx + half_w;
    gate.entry_gate_b.y = qy;
    gate.contour = {{qx - half_w, qy},
                    {qx + half_w, qy},
                    {qx + half_w, zy},
                    {qx - half_w, zy}};
    return gate;
}

TedaiJuanquEventConfig makeConfig()
{
    TedaiJuanquEventConfig cfg;
    cfg.enable = true;
    cfg.entry_radius_px = 120;
    cfg.dedup_frames = 5;
    cfg.track_timeout_ms = 5000;
    cfg.match_radius_px = 150;
    cfg.max_missed = 2;
    return cfg;
}

int runUpdate(ReelRegionTracker &tracker, int camera_id, const char *roi_id,
              int liuzhi_id, const std::vector<ReelRect> &boxes,
              const ReelEventGate &gate, long long now_ms,
              std::vector<ReelEnterEvent> *events_out = nullptr,
              ReelEnterDebug *debug = nullptr,
              const std::vector<ReelRect> &raw_boxes = {},
              const std::string &entry_mode = "cross",
              int entry_radius_px = 120)
{
    std::vector<ReelEnterEvent> events;
    tracker.update(camera_id, roi_id, liuzhi_id, boxes, gate, now_ms, &events,
                   debug, raw_boxes, entry_mode, entry_radius_px);
    if (events_out) *events_out = events;
    return (int)events.size();
}

} // namespace

int main()
{
    // E1) 区域外 -> 区域内跨过入口边：1 条 enter（圈外位置来自出界框池）
    {
        ReelRegionTracker tracker(makeConfig());
        ReelEventGate gate = makeFullGate(1000, 0, 1000, 1000);
        long long now = 1000;
        expect(runUpdate(tracker, 1, "inside", 1, {}, gate, now) == 0,
               "E1: empty baseline emits no event");
        now += 100;
        expect(runUpdate(tracker, 1, "inside", 1, {}, gate, now,
                         nullptr, nullptr, {makeBox(1000, -60)}) == 0,
               "E1: approach position outside region emits no event yet");
        now += 100;
        std::vector<ReelEnterEvent> events;
        int n = runUpdate(tracker, 1, "inside", 1, {makeBox(1000, 30)}, gate,
                          now, &events, nullptr, {}, "cross", 120);
        expect(n == 1 && events.size() == 1 && events[0].type == "enter" &&
                   events[0].x == 1000 && events[0].y == 30,
               "E1: crossing entry edge inward emits one enter");
    }

    // E2) 卷停在圈内压线抖动 -> 只报 1 条（戳与停留时长无关）
    {
        ReelRegionTracker tracker(makeConfig());
        ReelEventGate gate = makeFullGate(1000, 0, 1000, 1000);
        long long now = 2000;
        runUpdate(tracker, 1, "inside", 1, {}, gate, now);
        now += 100;
        runUpdate(tracker, 1, "inside", 1, {}, gate, now, nullptr, nullptr,
                  {makeBox(1000, -60)});
        now += 100;
        std::vector<ReelEnterEvent> events;
        runUpdate(tracker, 1, "inside", 1, {makeBox(1000, 30)}, gate, now,
                  &events);
        int enters = countType(events, "enter");
        for (int i = 0; i < 20; i++) {
            now += 100;
            std::vector<ReelEnterEvent> ev2;
            if (i % 2 == 0) {
                runUpdate(tracker, 1, "inside", 1, {}, gate, now, &ev2, nullptr,
                          {makeBox(1000, -8)});
            } else {
                runUpdate(tracker, 1, "inside", 1, {makeBox(1000, 20)}, gate,
                          now, &ev2);
            }
            enters += countType(ev2, "enter");
        }
        expect(enters == 1,
               "E2: long-staying wobbling reel emits exactly one enter");
    }

    // E3) 边界压线场景（cam3 实测复现）：链起点在圈外/区域外（滚近途中），
    //     卷中心滚到 qishi 点上（管线已判为区域内）-> 即报 1 条，不再依赖
    //     跨线方向判定
    {
        ReelRegionTracker tracker(makeConfig());
        ReelEventGate gate = makeFullGate(1000, 0, 1000, 1000);
        long long now = 3000;
        runUpdate(tracker, 1, "inside", 1, {}, gate, now, nullptr, nullptr, {},
                  "cross");
        now += 100;
        runUpdate(tracker, 1, "inside", 1, {}, gate, now, nullptr, nullptr,
                  {makeBox(954, -27)}, "cross");  // 圈内、区域外（滚近途中）
        now += 100;
        std::vector<ReelEnterEvent> events;
        ReelEnterDebug dbg;
        runUpdate(tracker, 1, "inside", 1, {makeBox(1001, 0)}, gate, now,
                  &events, &dbg, {}, "cross");      // 中心压在 qishi 点上
        expect(events.size() == 1 && events[0].x == 1001 &&
                   events[0].y == 0 && dbg.rule == ReelEnterDebug::RULE_CROSS,
               "E3: boundary position classified inside fires once");
    }

    // E4) 跨线但两端在圈外（远离 qishi）-> 不报
    {
        ReelRegionTracker tracker(makeConfig());
        ReelEventGate gate = makeFullGate(1000, 0, 1000, 1000);
        long long now = 4000;
        runUpdate(tracker, 1, "inside", 1, {}, gate, now);
        now += 100;
        runUpdate(tracker, 1, "inside", 1, {}, gate, now, nullptr, nullptr,
                  {makeBox(700, -60)});
        now += 100;
        std::vector<ReelEnterEvent> events;
        runUpdate(tracker, 1, "inside", 1, {makeBox(700, 30)}, gate, now,
                  &events);
        expect(events.empty(),
               "E4: crossing beyond qishi radius emits no enter");
    }

    // E5) 区域中间出现（不经过入口边）-> 不报
    {
        ReelRegionTracker tracker(makeConfig());
        ReelEventGate gate = makeFullGate(1000, 0, 1000, 1000);
        long long now = 5000;
        runUpdate(tracker, 1, "inside", 1, {}, gate, now);
        now += 100;
        std::vector<ReelEnterEvent> events;
        runUpdate(tracker, 1, "inside", 1, {makeBox(600, 600)}, gate, now,
                  &events);
        expect(events.empty(),
               "E5: reel appearing mid-region emits nothing");
    }

    // E6) cross 兜底：卷首次检出时已落在圈内（检测滞后，帧1漏检）-> 报 1 条
    {
        ReelRegionTracker tracker(makeConfig());
        ReelEventGate gate = makeFullGate(1000, 0, 1000, 1000);
        long long now = 6000;
        runUpdate(tracker, 1, "inside", 1, {}, gate, now, nullptr, nullptr, {},
                  "cross");
        now += 100;
        std::vector<ReelEnterEvent> events;
        ReelEnterDebug dbg;
        runUpdate(tracker, 1, "inside", 1, {makeBox(1000, 60)}, gate, now,
                  &events, &dbg, {}, "cross");
        expect(events.size() == 1 && events[0].y == 60 &&
                   dbg.rule == ReelEnterDebug::RULE_CIRCLE,
               "E6: first detection inside circle fires enter (fallback)");
        // 继续在圈内移动 -> 不重报
        now += 100;
        events.clear();
        runUpdate(tracker, 1, "inside", 1, {makeBox(1010, 90)}, gate, now,
                  &events, nullptr, {}, "cross");
        expect(events.empty(),
               "E6: moving inside circle afterwards emits nothing");
    }

    // E7) 兜底报过之后，反向（区域内 -> 区域外）不重复报
    {
        ReelRegionTracker tracker(makeConfig());
        ReelEventGate gate = makeFullGate(1000, 0, 1000, 1000);
        long long now = 7000;
        runUpdate(tracker, 1, "inside", 1, {}, gate, now, nullptr, nullptr, {},
                  "cross");
        now += 100;
        std::vector<ReelEnterEvent> events;
        runUpdate(tracker, 1, "inside", 1, {makeBox(1000, 60)}, gate, now,
                  &events, nullptr, {}, "cross");
        int enters = countType(events, "enter");
        now += 100;
        runUpdate(tracker, 1, "inside", 1, {}, gate, now, &events, nullptr,
                  {makeBox(1000, -30)}, "cross");
        enters += countType(events, "enter");
        expect(enters == 1,
               "E7: outward crossing after fallback emits no extra enter");
    }

    // E8) 卷出圈（往里走）后戳释放，下一个卷到来正常报
    {
        ReelRegionTracker tracker(makeConfig());
        ReelEventGate gate = makeFullGate(1000, 0, 1000, 1000);
        long long now = 8000;
        runUpdate(tracker, 1, "inside", 1, {}, gate, now);
        now += 100;
        runUpdate(tracker, 1, "inside", 1, {}, gate, now, nullptr, nullptr,
                  {makeBox(1000, -60)});
        now += 100;
        std::vector<ReelEnterEvent> events;
        runUpdate(tracker, 1, "inside", 1, {makeBox(1000, 30)}, gate, now,
                  &events);
        int enters = countType(events, "enter");
        now += 100;
        runUpdate(tracker, 1, "inside", 1, {makeBox(1000, 110)}, gate, now,
                  &events);
        enters += countType(events, "enter");
        // 出圈（dist=200 > 120）：链结束、戳取消
        now += 100;
        runUpdate(tracker, 1, "inside", 1, {makeBox(1000, 200)}, gate, now,
                  &events);
        enters += countType(events, "enter");
        // 新卷到来：新轨迹正常报
        now += 100;
        runUpdate(tracker, 1, "inside", 1, {}, gate, now, nullptr, nullptr,
                  {makeBox(1000, -60)});
        now += 100;
        runUpdate(tracker, 1, "inside", 1, {makeBox(1000, 30)}, gate, now,
                  &events);
        enters += countType(events, "enter");
        expect(enters == 2,
               "E8: flag released after leaving circle, next reel fires");
    }

    // E9) 断档重建基线后同卷不重报（戳跨断档保持）
    {
        ReelRegionTracker tracker(makeConfig());
        ReelEventGate gate = makeFullGate(1000, 0, 1000, 1000);
        long long now = 9000;
        runUpdate(tracker, 1, "inside", 1, {}, gate, now);
        now += 100;
        runUpdate(tracker, 1, "inside", 1, {}, gate, now, nullptr, nullptr,
                  {makeBox(1000, -60)});
        now += 100;
        std::vector<ReelEnterEvent> events;
        runUpdate(tracker, 1, "inside", 1, {makeBox(1000, 30)}, gate, now,
                  &events);
        int enters = countType(events, "enter");
        // 断档 6s：重建基线；同卷仍在圈内
        now += 6000;
        runUpdate(tracker, 1, "inside", 1, {makeBox(1000, -5)}, gate, now,
                  &events);
        enters += countType(events, "enter");
        now += 100;
        runUpdate(tracker, 1, "inside", 1, {makeBox(1000, 20)}, gate, now,
                  &events);
        enters += countType(events, "enter");
        expect(enters == 1,
               "E9: fired flag survives baseline rebuild, no duplicate");
    }

    // E10) 调试字段：baseline 标记 / has_event / rule=cross / distance / 运动线段
    {
        ReelRegionTracker tracker(makeConfig());
        ReelEventGate gate = makeFullGate(1000, 0, 1000, 1000);
        long long now = 10000;
        std::vector<ReelEnterEvent> events;
        ReelEnterDebug dbg;
        tracker.update(1, "inside", 1, {}, gate, now, &events, &dbg);
        expect(dbg.baseline, "E10: debug marks baseline");

        now += 100;
        tracker.update(1, "inside", 1, {}, gate, now, &events, &dbg,
                       {makeBox(1000, -60)});
        expect(!dbg.has_event && !dbg.baseline,
               "E10: approach frame emits nothing");

        now += 100;
        events.clear();
        dbg = ReelEnterDebug();
        tracker.update(1, "inside", 1, {makeBox(1000, 35)}, gate, now, &events,
                       &dbg);
        expect(dbg.has_event && dbg.rule == ReelEnterDebug::RULE_CROSS &&
                   dbg.distance > 0.0 && dbg.distance < 120.0 &&
                   !dbg.event_id.empty(),
               "E10: fired frame reports rule=cross and distance");
        expect(dbg.motion.size() == 1 && dbg.motion[0].from.y == -60 &&
                   dbg.motion[0].to.y == 35,
               "E10: enter motion segment recorded");
    }

    // E11) 未配置 qishi -> 不发 enter
    {
        ReelRegionTracker tracker(makeConfig());
        ReelEventGate no_axis;
        long long now = 11000;
        std::vector<ReelEnterEvent> events;
        tracker.update(4, "outside", 2, {makeBox(300, 700)}, no_axis, now,
                       &events);
        now += 100;
        events.clear();
        tracker.update(4, "outside", 2, {makeBox(300, 500)}, no_axis, now,
                       &events);
        expect(events.empty(),
               "E11: no qishi configured emits no enter");
    }

    // E12) 事件字段：camera_id / roi_id / liuzhi_id 保持
    {
        ReelRegionTracker tracker(makeConfig());
        ReelEventGate gate = makeFullGate(1000, 0, 1000, 1000);
        long long now = 12000;
        runUpdate(tracker, 5, "outside", 2, {}, gate, now);
        now += 100;
        runUpdate(tracker, 5, "outside", 2, {}, gate, now, nullptr, nullptr,
                  {makeBox(1000, -60)});
        now += 100;
        std::vector<ReelEnterEvent> events;
        runUpdate(tracker, 5, "outside", 2, {makeBox(1000, 30)}, gate, now,
                  &events);
        expect(events.size() == 1 && events[0].camera_id == 5 &&
                   events[0].roi_id == "outside" && events[0].liuzhi_id == 2 &&
                   events[0].type == "enter" && events[0].width == 100 &&
                   events[0].height == 100,
               "E12: event carries camera/roi/liuzhi and box size");
    }

    // event_id 形状与唯一性
    {
        std::string id = makeReelEventId();
        expect(id.rfind("evt-", 0) == 0 && id.size() == 40,
               "event id has evt-uuid format");
        std::string id2 = makeReelEventId();
        expect(id != id2, "event ids are unique");
    }

    // L1) 跨线离开：沿轴移动跨过出口感应线 -> 1 条 leave；不重复报；持续可见 -> left_visible
    {
        ReelEventGate vg = makeFullGate(1000, 0, 1000, 1000);

        ReelRegionTracker tracker(makeConfig());
        long long now = 100000;
        std::vector<ReelEnterEvent> events;
        ReelEnterDebug dbg;
        // 起点放在圈外（dist=150 > 120），避免触发圈内首次检出兜底
        tracker.update(1, "inside", 1, {makeBox(1000, 150)}, vg, now, &events,
                       &dbg);
        expect(dbg.baseline && countType(events, "enter") == 0,
               "L1: baseline before crossing");

        int leave_count = 0;
        ReelEnterEvent leave_ev;
        int left_marker_y = -1;
        int dup_y = -1;
        const int ys[] = {250, 400, 550, 700, 850, 1000, 1150, 1300};
        for (int i = 0; i < 8; i++) {
            now += 100;
            events.clear();
            tracker.update(1, "inside", 1, {makeBox(1000, ys[i])}, vg, now,
                           &events, &dbg);
            for (const auto &ev : events) {
                if (ev.type == "leave") {
                    leave_count++;
                    leave_ev = ev;
                }
            }
            if (!dbg.left_visible.empty()) left_marker_y = dbg.left_visible[0].y;
            if (!dbg.duplicated.empty()) dup_y = dbg.duplicated[0].y;
        }
        expect(leave_count == 1 && leave_ev.type == "leave" && leave_ev.y == 1000,
               "L1: crossing exit gate emits exactly one leave");
        expect(left_marker_y == 1000, "L1: red box only on the crossing frame");
        expect(dup_y == 1150, "L1: post-leave wobble suppressed by leave cache");
        expect(dbg.left_count == 0, "L1: no persistent red box after leave");

        // 已报离开的卷被淘汰后重现 -> 视为新卷，不再发 leave
        for (int i = 0; i < 4; i++) {
            now += 100;
            events.clear();
            tracker.update(1, "inside", 1, {}, vg, now, &events, &dbg);
        }
        now += 100;
        events.clear();
        tracker.update(1, "inside", 1, {makeBox(1000, 1300)}, vg, now, &events, &dbg);
        leave_count = 0;
        for (const auto &ev : events) {
            if (ev.type == "leave") leave_count++;
        }
        expect(leave_count == 0, "L1: reappearing reel emits no extra leave");
    }

    // L2) 未跨线：在区域内往返移动，不发 leave
    {
        ReelEventGate vg = makeFullGate(1000, 0, 1000, 1000);

        ReelRegionTracker tracker(makeConfig());
        long long now = 200000;
        std::vector<ReelEnterEvent> events;
        ReelEnterDebug dbg;
        tracker.update(1, "inside", 1, {makeBox(1000, 100)}, vg, now, &events, &dbg);
        int leave_count = 0;
        const int ys[] = {250, 400, 250, 100, 250};
        for (int i = 0; i < 5; i++) {
            now += 100;
            events.clear();
            tracker.update(1, "inside", 1, {makeBox(1000, ys[i])}, vg, now,
                           &events, &dbg);
            for (const auto &ev : events) {
                if (ev.type == "leave") leave_count++;
            }
        }
        expect(leave_count == 0, "L2: moving without crossing emits no leave");
    }

    // L3) 未配置感应线（has_gate=false）：跨过 zhongzhi 也不发 leave
    {
        ReelEventGate gate;
        gate.has_axis = true;
        gate.qishi.x = 1000;
        gate.qishi.y = 0;
        gate.zhongzhi.x = 1000;
        gate.zhongzhi.y = 1000;

        ReelRegionTracker tracker(makeConfig());
        long long now = 300000;
        std::vector<ReelEnterEvent> events;
        ReelEnterDebug dbg;
        tracker.update(1, "inside", 1, {makeBox(1000, 100)}, gate, now, &events, &dbg);
        int leave_count = 0;
        const int ys[] = {250, 400, 550, 700, 850, 1000, 1150};
        for (int i = 0; i < 7; i++) {
            now += 100;
            events.clear();
            tracker.update(1, "inside", 1, {makeBox(1000, ys[i])}, gate, now,
                           &events, &dbg);
            for (const auto &ev : events) {
                if (ev.type == "leave") leave_count++;
            }
        }
        expect(leave_count == 0, "L3: no gate configured emits no leave");
    }

    // L4) 未跨线的丢帧：轨迹保持原位，无标记无事件
    {
        ReelEventGate gate;
        gate.has_axis = true;
        gate.qishi.x = 1000;
        gate.qishi.y = 0;
        gate.zhongzhi.x = 1000;
        gate.zhongzhi.y = 1000;

        ReelRegionTracker tracker(makeConfig());
        long long now = 400000;
        std::vector<ReelEnterEvent> events;
        ReelEnterDebug dbg;
        tracker.update(1, "inside", 1, {makeBox(600, 600)}, gate, now, &events, &dbg);
        now += 100;
        events.clear();
        tracker.update(1, "inside", 1, {}, gate, now, &events, &dbg,
                       {makeBox(650, 650)});
        expect(dbg.left_count == 0 && events.empty(),
               "L4: track miss without crossing -> no marker");
    }

    // L5) leave 之后的后续帧：出界框仍可见也不再发 leave、不再画红框
    {
        ReelEventGate vg = makeFullGate(1000, 0, 1000, 1000);

        ReelRegionTracker tracker(makeConfig());
        long long now = 450000;
        std::vector<ReelEnterEvent> events;
        ReelEnterDebug dbg;
        tracker.update(1, "inside", 1, {makeBox(1000, 100)}, vg, now, &events, &dbg);
        const int ys[] = {250, 400, 550, 700, 850, 1000, 1150};
        for (int i = 0; i < 7; i++) {
            now += 100;
            events.clear();
            tracker.update(1, "inside", 1, {makeBox(1000, ys[i])}, vg, now,
                           &events, &dbg);
        }

        now += 100;
        events.clear();
        tracker.update(1, "inside", 1, {}, vg, now, &events, &dbg,
                       {makeBox(1000, 1300)});
        expect(events.empty() && dbg.left_count == 0,
               "L5: after leave: later raw frames emit nothing");

        now += 100;
        events.clear();
        tracker.update(1, "inside", 1, {}, vg, now, &events, &dbg,
                       {makeBox(1000, 1450)});
        expect(events.empty() && dbg.left_count == 0,
               "L5: after leave: raw frames keep emitting nothing");
    }

    // L6) 出界框跨线离开：上一帧区域内 -> 本帧区域框为空、只有出界 raw 框，
    //     运动线段跨过出口感应线 -> 1 条 leave + 本帧红框（现场 camera2 形态）
    {
        ReelEventGate vg = makeFullGate(1000, 0, 1000, 1000);

        ReelRegionTracker tracker(makeConfig());
        long long now = 500000;
        std::vector<ReelEnterEvent> events;
        ReelEnterDebug dbg;
        tracker.update(2, "inside", 1, {makeBox(1000, 900)}, vg, now, &events,
                       &dbg);
        expect(events.empty() && dbg.baseline, "L6: baseline before exit");

        now += 100;
        events.clear();
        tracker.update(2, "inside", 1, {}, vg, now, &events, &dbg,
                       {makeBox(1000, 1040)});
        int leave_count = countType(events, "leave");
        expect(leave_count == 1 && events[0].camera_id == 2 &&
                   events[0].roi_id == "inside" && events[0].liuzhi_id == 1 &&
                   events[0].y == 1040,
               "L6: exited box crossing gate emits one leave");
        expect(dbg.left_count == 1 && dbg.left_visible.size() == 1 &&
                   dbg.left_visible[0].y == 1040,
               "L6: leave frame draws red box on exited box");
        expect(dbg.motion.size() == 1 && dbg.motion[0].crossed &&
                   dbg.motion[0].from.y == 900 && dbg.motion[0].to.y == 1040,
               "L6: motion segment recorded as crossed");

        now += 100;
        events.clear();
        tracker.update(2, "inside", 1, {}, vg, now, &events, &dbg,
                       {makeBox(1000, 1180)});
        leave_count = countType(events, "leave");
        expect(leave_count == 0 && dbg.left_count == 0,
               "L6: later frames emit nothing further");
    }

    // L7) 出界框未跨线：不发 leave，轨迹保持原位不被劫持
    {
        ReelEventGate vg = makeFullGate(1000, 0, 1000, 1000);

        ReelRegionTracker tracker(makeConfig());
        long long now = 600000;
        std::vector<ReelEnterEvent> events;
        ReelEnterDebug dbg;
        tracker.update(1, "inside", 1, {makeBox(1000, 700)}, vg, now, &events,
                       &dbg);

        now += 100;
        events.clear();
        tracker.update(1, "inside", 1, {}, vg, now, &events, &dbg,
                       {makeBox(1000, 840)});
        expect(countType(events, "leave") == 0 && events.empty(),
               "L7: exited box without crossing emits nothing");

        now += 100;
        events.clear();
        tracker.update(1, "inside", 1, {makeBox(1010, 700)}, vg, now, &events,
                       &dbg);
        expect(events.empty() && dbg.tracked_count == 1,
               "L7: track not hijacked, region rematch works");
    }

    // L8) 线段跨过 gate 但本帧中心仍在区域多边形内 -> 不发 leave
    //     三角形多边形把 gate 段包在内部：中心始终在多边形内，即使运动
    //     线段与 gate 段相交（旧侧别判定会发，新"中心出区"判定不发）
    {
        ReelEventGate vg = makeFullGate(1000, 0, 1000, 1000);
        vg.contour = {{0, 0}, {2000, 0}, {1000, 2000}};

        ReelRegionTracker tracker(makeConfig());
        long long now = 800000;
        std::vector<ReelEnterEvent> events;
        ReelEnterDebug dbg;
        tracker.update(1, "inside", 1, {makeBox(1000, 900)}, vg, now, &events,
                       &dbg);
        int leave_count = 0;
        const int ys[] = {1000, 1150, 1300};
        for (int i = 0; i < 3; i++) {
            now += 100;
            events.clear();
            tracker.update(1, "inside", 1, {makeBox(1000, ys[i])}, vg, now,
                           &events, &dbg);
            for (const auto &ev : events) {
                if (ev.type == "leave") leave_count++;
            }
        }
        expect(leave_count == 0,
               "L8: crossing gate inside polygon emits no leave");
    }

    // L9) leave 后同卷中心抖回区内再出去 -> 只发一次（leave 位置缓存）
    {
        ReelEventGate vg = makeFullGate(1000, 0, 1000, 1000);

        ReelRegionTracker tracker(makeConfig());
        long long now = 900000;
        std::vector<ReelEnterEvent> events;
        ReelEnterDebug dbg;
        tracker.update(1, "inside", 1, {makeBox(1000, 900)}, vg, now, &events,
                       &dbg);
        int leave_count = 0;
        // 跨线离开（出界框），轨迹随即丢弃
        now += 100;
        tracker.update(1, "inside", 1, {}, vg, now, &events, &dbg,
                       {makeBox(1000, 1040)});
        for (const auto &ev : events) {
            if (ev.type == "leave") leave_count++;
        }
        // 中心抖回区内（距 leave 位置 50px < 150px）：不建轨迹
        now += 100;
        events.clear();
        tracker.update(1, "inside", 1, {makeBox(1000, 990)}, vg, now, &events,
                       &dbg);
        // 再跨线出去：无轨迹 -> 不再发 leave
        now += 100;
        events.clear();
        tracker.update(1, "inside", 1, {}, vg, now, &events, &dbg,
                       {makeBox(1000, 1100)});
        for (const auto &ev : events) {
            if (ev.type == "leave") leave_count++;
        }
        expect(leave_count == 1,
               "L9: wobble-back after leave emits no second leave");
    }

    // L10) A 卷 leave 后，正常在跟的 B 卷仍能自己发 leave（防串卷）
    {
        ReelEventGate vg = makeFullGate(1000, 0, 1000, 1000);

        ReelRegionTracker tracker(makeConfig());
        long long now = 1000000;
        std::vector<ReelEnterEvent> events;
        ReelEnterDebug dbg;
        tracker.update(1, "inside", 1, {makeBox(1000, 900), makeBox(1000, 600)},
                       vg, now, &events, &dbg);
        int leave_count = 0;
        int first_y = -1;
        int second_y = -1;
        // A 卷跨线离开（出界框），B 卷继续在区域内被跟踪
        now += 100;
        events.clear();
        tracker.update(1, "inside", 1, {makeBox(1000, 600)}, vg, now, &events,
                       &dbg, {makeBox(1000, 1040)});
        for (const auto &ev : events) {
            if (ev.type == "leave") {
                leave_count++;
                first_y = ev.y;
            }
        }
        // B 卷逐步下移后也跨线离开（A 已丢弃，不会抢 B 的框/号）
        now += 100;
        events.clear();
        tracker.update(1, "inside", 1, {makeBox(1000, 750)}, vg, now, &events,
                       &dbg);
        now += 100;
        events.clear();
        tracker.update(1, "inside", 1, {makeBox(1000, 900)}, vg, now, &events,
                       &dbg);
        now += 100;
        events.clear();
        tracker.update(1, "inside", 1, {makeBox(1000, 1000)}, vg, now, &events,
                       &dbg);
        for (const auto &ev : events) {
            if (ev.type == "leave") {
                leave_count++;
                second_y = ev.y;
            }
        }
        expect(leave_count == 2 && first_y == 1040 && second_y == 1000,
               "L10: follower reel still fires its own leave after lead reel");
    }

    // A 系列：appear 模式（cam5 下卷工位）—— 区域内出现卷即报 enter
    // A1) 区域内出现卷 -> 1 条 enter，坐标即出现位置
    {
        ReelRegionTracker tracker(makeConfig());
        ReelEventGate gate = makeFullGate(1000, 0, 1000, 1000);
        long long now = 200000;
        runUpdate(tracker, 5, "outside", 2, {}, gate, now, nullptr, nullptr,
                  {}, "appear");
        now += 100;
        std::vector<ReelEnterEvent> events;
        runUpdate(tracker, 5, "outside", 2, {makeBox(800, 500)}, gate, now,
                  &events, nullptr, {}, "appear");
        expect(events.size() == 1 && events[0].type == "enter" &&
                   events[0].camera_id == 5 && events[0].roi_id == "outside" &&
                   events[0].liuzhi_id == 2 && events[0].x == 800 &&
                   events[0].y == 500,
               "A1: appear mode emits one enter at appearance position");
    }

    // A2) 卷持续可见（长停 + 抖动）-> 仍只有 1 条
    {
        ReelRegionTracker tracker(makeConfig());
        ReelEventGate gate = makeFullGate(1000, 0, 1000, 1000);
        long long now = 210000;
        runUpdate(tracker, 1, "inside", 1, {}, gate, now, nullptr, nullptr, {},
                  "appear");
        now += 100;
        std::vector<ReelEnterEvent> events;
        runUpdate(tracker, 1, "inside", 1, {makeBox(800, 500)}, gate, now,
                  &events, nullptr, {}, "appear");
        int enters = countType(events, "enter");
        for (int i = 0; i < 30; i++) {
            now += 100;
            events.clear();
            ReelRect b = (i % 2 == 0) ? makeBox(805, 505) : makeBox(800, 500);
            runUpdate(tracker, 1, "inside", 1, {b}, gate, now, &events,
                      nullptr, {}, "appear");
            enters += countType(events, "enter");
        }
        expect(enters == 1,
               "A2: appear mode long-staying reel emits exactly one enter");
    }

    // A3) 卷消失后新卷出现在别处 -> 再报 1 条
    {
        ReelRegionTracker tracker(makeConfig());
        ReelEventGate gate = makeFullGate(1000, 0, 1000, 1000);
        long long now = 220000;
        runUpdate(tracker, 5, "outside", 2, {}, gate, now, nullptr, nullptr,
                  {}, "appear");
        now += 100;
        std::vector<ReelEnterEvent> events;
        runUpdate(tracker, 5, "outside", 2, {makeBox(800, 500)}, gate, now,
                  &events, nullptr, {}, "appear");
        int enters = countType(events, "enter");
        // 卷被吊走：区域内无检测
        now += 100;
        runUpdate(tracker, 5, "outside", 2, {}, gate, now, &events, nullptr,
                  {}, "appear");
        enters += countType(events, "enter");
        // 新卷出现
        now += 100;
        runUpdate(tracker, 5, "outside", 2, {makeBox(1200, 700)}, gate, now,
                  &events, nullptr, {}, "appear");
        enters += countType(events, "enter");
        expect(enters == 2 && events[0].x == 1200 && events[0].y == 700,
               "A3: after reel removed, next appearance fires again");
    }

    // A4) 断档重建基线后同卷不重报
    {
        ReelRegionTracker tracker(makeConfig());
        ReelEventGate gate = makeFullGate(1000, 0, 1000, 1000);
        long long now = 230000;
        runUpdate(tracker, 5, "outside", 2, {}, gate, now, nullptr, nullptr,
                  {}, "appear");
        now += 100;
        std::vector<ReelEnterEvent> events;
        runUpdate(tracker, 5, "outside", 2, {makeBox(800, 500)}, gate, now,
                  &events, nullptr, {}, "appear");
        int enters = countType(events, "enter");
        now += 6000;  // 断档 > track_timeout_ms
        runUpdate(tracker, 5, "outside", 2, {makeBox(805, 505)}, gate, now,
                  &events, nullptr, {}, "appear");
        enters += countType(events, "enter");
        expect(enters == 1,
               "A4: appear flag survives baseline rebuild");
    }

    // A5) 链起点在区域外（出界框，交接途中）-> 不报；滚进区域内 -> 报 1 条
    {
        ReelRegionTracker tracker(makeConfig());
        ReelEventGate gate = makeFullGate(1000, 0, 1000, 1000);
        long long now = 240000;
        runUpdate(tracker, 5, "outside", 2, {}, gate, now, nullptr, nullptr,
                  {}, "appear");
        now += 100;
        std::vector<ReelEnterEvent> events;
        runUpdate(tracker, 5, "outside", 2, {}, gate, now, &events, nullptr,
                  {makeBox(1000, -60)}, "appear");
        expect(events.empty(),
               "A5: appear start outside region emits no enter");
        now += 100;
        runUpdate(tracker, 5, "outside", 2, {makeBox(1000, 30)}, gate, now,
                  &events, nullptr, {}, "appear");
        expect(countType(events, "enter") == 1,
               "A5: rolling into region fires exactly one enter");
    }

    // A6) appear 模式下 leave 判定不受影响：卷滚过出口感应线 -> 1 条 leave
    {
        ReelRegionTracker tracker(makeConfig());
        ReelEventGate vg = makeFullGate(1000, 0, 1000, 1000);
        long long now = 250000;
        std::vector<ReelEnterEvent> events;
        ReelEnterDebug dbg;
        tracker.update(5, "outside", 2, {makeBox(1000, 100)}, vg, now, &events,
                       &dbg, {}, "appear");
        int enters = countType(events, "enter");
        int leave_count = 0;
        const int ys[] = {250, 400, 550, 700, 850, 1000, 1150};
        for (int i = 0; i < 7; i++) {
            now += 100;
            events.clear();
            tracker.update(5, "outside", 2, {makeBox(1000, ys[i])}, vg, now,
                           &events, &dbg, {}, "appear");
            enters += countType(events, "enter");
            leave_count += countType(events, "leave");
        }
        expect(enters == 1 && leave_count == 1,
               "A6: appear mode leave still works, no extra enter");
    }

    // M 系列：多卷同时在入口圈（多链模型）
    // M1) 现场复现：先入的卷已报且停留，后一卷滚入 -> 两卷各报一次
    {
        ReelRegionTracker tracker(makeConfig());
        ReelEventGate gate = makeFullGate(1000, 0, 1000, 1000);
        long long now = 300000;
        std::vector<ReelEnterEvent> events;
        // 帧1：卷 Y 首次出现在圈内区域内 -> 报（rule=circle）
        runUpdate(tracker, 1, "inside", 1, {makeBox(1000, 60)}, gate, now,
                  &events, nullptr, {}, "cross");
        int enters = countType(events, "enter");
        // 帧2：Y 稍动 + 卷 X 在区域外滚近（橙框位置）-> X 建新链，不报
        now += 100;
        runUpdate(tracker, 1, "inside", 1, {makeBox(1010, 90)}, gate, now,
                  &events, nullptr, {makeBox(954, -27)}, "cross");
        enters += countType(events, "enter");
        // 帧3：X 滚进区域内，Y 继续在区域内 -> X 报一条，Y 不重报
        now += 100;
        runUpdate(tracker, 1, "inside", 1,
                  {makeBox(1020, 120), makeBox(1001, 0)}, gate, now, &events,
                  nullptr, {}, "cross");
        enters += countType(events, "enter");
        bool second_at_x =
            events.size() == 1 && events[0].x == 1001 && events[0].y == 0;
        expect(enters == 2 && second_at_x,
               "M1: follower reel fires its own enter while lead reel stays");
    }

    // M2) 两个卷同时滚入（同一请求）-> 各报一条
    {
        ReelRegionTracker tracker(makeConfig());
        ReelEventGate gate = makeFullGate(1000, 0, 1000, 1000);
        long long now = 310000;
        std::vector<ReelEnterEvent> events;
        runUpdate(tracker, 1, "inside", 1, {}, gate, now, &events);  // baseline
        now += 100;
        runUpdate(tracker, 1, "inside", 1, {}, gate, now, &events, nullptr,
                  {makeBox(960, -30), makeBox(1040, -30)}, "cross");
        expect(countType(events, "enter") == 0,
               "M2: two approaching raws emit nothing");
        now += 100;
        runUpdate(tracker, 1, "inside", 1,
                  {makeBox(960, 20), makeBox(1040, 20)}, gate, now, &events,
                  nullptr, {}, "cross");
        expect(countType(events, "enter") == 2,
               "M2: two reels entering together fire two enters");
    }

    // M3) 同一卷的重复重叠框 -> 只报一条（重复检测防护）
    {
        ReelRegionTracker tracker(makeConfig());
        ReelEventGate gate = makeFullGate(1000, 0, 1000, 1000);
        long long now = 320000;
        std::vector<ReelEnterEvent> events;
        runUpdate(tracker, 1, "inside", 1, {}, gate, now, &events);
        now += 100;
        runUpdate(tracker, 1, "inside", 1,
                  {makeBox(1000, 50), makeBox(1015, 55)}, gate, now, &events,
                  nullptr, {}, "cross");
        expect(countType(events, "enter") == 1,
               "M3: duplicate overlapping boxes emit one enter");
        now += 100;
        runUpdate(tracker, 1, "inside", 1,
                  {makeBox(1005, 60), makeBox(1020, 62)}, gate, now, &events,
                  nullptr, {}, "cross");
        expect(countType(events, "enter") == 0,
               "M3: duplicates afterwards emit nothing");
    }

    // A7) appear 模式：两卷同帧出现在区域内 -> 各报一条
    {
        ReelRegionTracker tracker(makeConfig());
        ReelEventGate gate = makeFullGate(1000, 0, 1000, 1000);
        long long now = 330000;
        std::vector<ReelEnterEvent> events;
        runUpdate(tracker, 5, "outside", 2, {}, gate, now, nullptr, nullptr,
                  {}, "appear");
        now += 100;
        runUpdate(tracker, 5, "outside", 2,
                  {makeBox(800, 500), makeBox(1300, 600)}, gate, now, &events,
                  nullptr, {}, "appear");
        expect(countType(events, "enter") == 2,
               "A7: appear mode two simultaneous reels fire two enters");
    }

    std::printf("\n%s (%d failure(s))\n", g_failed == 0 ? "ALL PASS" : "FAILED",
                g_failed);
    return g_failed == 0 ? 0 : 1;
}
