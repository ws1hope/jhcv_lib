// 盘卷进入区域事件跟踪器单测（不依赖模型/HTTP）
//
// 覆盖：
//  1. 首次请求只建基线，不发事件
//  2. 同一盘卷持续存在，不发事件
//  3. 入口附近新增盘卷 -> 1 条 enter
//  4. 入口附近同时新增两个 -> 只发离 qishi 最近的一条
//  5. 区域中间突然出现 -> 不发
//  6. 漏检后同一盘卷重现 -> 去重缓存生效，不发
//  7. 未配置 qishi（camera4 现状）-> 新出现即进入，取 y 最小
//  8. 超过 track_timeout_ms 未请求 -> 重建基线，不发
// 10. 跨过出口感应线 -> 1 条 leave；红框只在触发帧；抖回区内不二次发
// 11. 在区域内往返移动（未跨线）-> 不发 leave
// 12. 未配置感应线（has_gate=false）-> 不发 leave
// 13/14. leave 之后不再有标记/事件（轨迹发完即弃）
// 15. 出界框跨线 -> 1 条 leave + 触发帧红框
// 16. 出界框未跨线 -> 不发 leave，轨迹不被劫持
// 17. 出界框不参与 enter
// 18. 线段跨过 gate 但本帧中心仍在区域多边形内 -> 不发 leave
// 19. leave 后中心抖回区内再出去 -> 只发一次（leave 位置缓存）
// 20. A 卷 leave 后，正常在跟的 B 卷仍能自己发 leave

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

ReelEventGate makeGate(int qx, int qy, int zx, int zy)
{
    ReelEventGate gate;
    gate.has_axis = true;
    gate.qishi.x = qx;
    gate.qishi.y = qy;
    gate.zhongzhi.x = zx;
    gate.zhongzhi.y = zy;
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
              ReelEnterEvent *first_event = nullptr)
{
    std::vector<ReelEnterEvent> events;
    tracker.update(camera_id, roi_id, liuzhi_id, boxes, gate, now_ms, &events);
    if (!events.empty() && first_event) *first_event = events.front();
    return (int)events.size();
}

} // namespace

int main()
{
    const ReelEventGate gate = makeGate(1000, 100, 200, 1000);

    // 1/2) 基线 + 同卷持续
    {
        ReelRegionTracker tracker(makeConfig());
        long long now = 1000;
        expect(runUpdate(tracker, 1, "inside", 1, {makeBox(600, 600)}, gate, now) == 0,
               "baseline emits no event");
        now += 100;
        expect(runUpdate(tracker, 1, "inside", 1, {makeBox(610, 600)}, gate, now) == 0,
               "same reel emits no event");
    }

    // 3) 入口附近新增
    {
        ReelRegionTracker tracker(makeConfig());
        long long now = 2000;
        runUpdate(tracker, 1, "inside", 1, {makeBox(600, 600)}, gate, now);
        now += 100;
        ReelEnterEvent ev;
        int n = runUpdate(tracker, 1, "inside", 1,
                          {makeBox(600, 600), makeBox(1000, 100)}, gate, now, &ev);
        expect(n == 1 && ev.camera_id == 1 && ev.roi_id == "inside" &&
                   ev.liuzhi_id == 1 && ev.type == "enter" && ev.x == 1000 &&
                   ev.y == 100,
               "new reel near qishi emits one enter");
    }

    // 4) 入口附近同时新增两个：只报离 qishi 最近的一个
    {
        ReelRegionTracker tracker(makeConfig());
        long long now = 3000;
        runUpdate(tracker, 1, "inside", 1, {}, gate, now);  // 空基线
        now += 100;
        ReelEnterEvent ev;
        int n = runUpdate(tracker, 1, "inside", 1,
                          {makeBox(1000, 100), makeBox(950, 160)}, gate, now, &ev);
        expect(n == 1 && ev.x == 1000 && ev.y == 100,
               "two new reels near qishi -> only nearest one");
    }

    // 5) 区域中间突然出现：不发
    {
        ReelRegionTracker tracker(makeConfig());
        long long now = 4000;
        runUpdate(tracker, 1, "inside", 1, {makeBox(600, 600)}, gate, now);
        now += 100;
        expect(runUpdate(tracker, 1, "inside", 1,
                         {makeBox(600, 600), makeBox(300, 900)}, gate, now) == 0,
               "reel appearing mid-region emits nothing");
    }

    // 6) 漏检后同一盘卷重现：去重缓存生效
    {
        ReelRegionTracker tracker(makeConfig());
        long long now = 5000;
        runUpdate(tracker, 1, "inside", 1, {}, gate, now);  // 空基线
        now += 100;
        expect(runUpdate(tracker, 1, "inside", 1, {makeBox(1000, 100)}, gate, now) == 1,
               "first appearance near qishi emits one enter");
        for (int i = 0; i < 4; i++) {
            now += 100;
            runUpdate(tracker, 1, "inside", 1, {}, gate, now);
        }
        now += 100;
        expect(runUpdate(tracker, 1, "inside", 1, {makeBox(1000, 100)}, gate, now) == 0,
               "reappearing reel suppressed by dedup cache");
    }

    // 7) camera4 outside：未配置 qishi -> 新出现即进入，取 y 最小
    {
        ReelRegionTracker tracker(makeConfig());
        ReelEventGate no_axis;
        long long now = 6000;
        expect(runUpdate(tracker, 4, "outside", 2, {makeBox(300, 700)}, no_axis,
                         now) == 0,
               "cam4 baseline emits no event");
        now += 100;
        ReelEnterEvent ev;
        int n = runUpdate(tracker, 4, "outside", 2,
                          {makeBox(300, 700), makeBox(300, 500), makeBox(320, 620)},
                          no_axis, now, &ev);
        expect(n == 1 && ev.camera_id == 4 && ev.roi_id == "outside" &&
                   ev.liuzhi_id == 2 && ev.y == 500,
               "cam4 fallback picks smallest y");
    }

    // 8) 超过 track_timeout_ms：重建基线，不发事件
    {
        ReelRegionTracker tracker(makeConfig());
        long long now = 7000;
        runUpdate(tracker, 1, "inside", 1, {makeBox(600, 600)}, gate, now);
        now += 6000;  // > 5000ms
        expect(runUpdate(tracker, 1, "inside", 1,
                         {makeBox(600, 600), makeBox(1000, 100)}, gate, now) == 0,
               "timeout rebuilds baseline without events");
    }

    // 9) 调试信息：命中规则 / 距离
    {
        ReelRegionTracker tracker(makeConfig());
        long long now = 8000;
        std::vector<ReelEnterEvent> events;
        ReelEnterDebug dbg;
        tracker.update(1, "inside", 1, {}, gate, now, &events, &dbg);
        expect(dbg.baseline, "debug marks baseline");

        now += 100;
        tracker.update(1, "inside", 1, {makeBox(1000, 100)}, gate, now, &events, &dbg);
        expect(dbg.has_event && dbg.rule == ReelEnterDebug::RULE_DIST &&
                   dbg.distance < 1.0,
               "debug reports dist rule");

        // 圆外新框（旧 t 规则可命中）现在被拒绝：入口只认 dist
        now += 100;
        std::vector<ReelEnterEvent> ev2;
        tracker.update(1, "inside", 1,
                       {makeBox(1000, 100), makeBox(880, 235)}, gate, now, &ev2,
                       &dbg);
        expect(!dbg.has_event && dbg.rejected.size() == 1,
               "debug: box beyond dist radius is rejected");
    }

    // event_id 形状与唯一性
    {
        std::string id = makeReelEventId();
        expect(id.rfind("evt-", 0) == 0 && id.size() == 40,
               "event id has evt-uuid format");
        std::string id2 = makeReelEventId();
        expect(id != id2, "event ids are unique");
    }

    // 10) 跨线离开：沿轴移动跨过出口感应线 -> 1 条 leave；不重复报；持续可见 -> left_visible
    {
        ReelEventGate vg;
        vg.has_axis = true;
        vg.qishi.x = 1000;
        vg.qishi.y = 0;
        vg.zhongzhi.x = 1000;
        vg.zhongzhi.y = 1000;
        vg.has_gate = true;
        vg.gate_a.x = 400;
        vg.gate_a.y = 1000;
        vg.gate_b.x = 1600;
        vg.gate_b.y = 1000;

        ReelRegionTracker tracker(makeConfig());
        long long now = 10000;
        std::vector<ReelEnterEvent> events;
        ReelEnterDebug dbg;
        tracker.update(1, "inside", 1, {makeBox(1000, 100)}, vg, now, &events, &dbg);
        expect(events.empty() && dbg.baseline, "leave: baseline before crossing");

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
               "crossing exit gate emits exactly one leave");
        expect(left_marker_y == 1000, "red box only on the crossing frame");
        expect(dup_y == 1150, "post-leave wobble suppressed by leave cache");
        expect(dbg.left_count == 0, "no persistent red box after leave");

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
        expect(leave_count == 0, "reappearing reel emits no extra leave");
    }

    // 11) 未跨线：在区域内往返移动，不发 leave
    {
        ReelEventGate vg;
        vg.has_axis = true;
        vg.qishi.x = 1000;
        vg.qishi.y = 0;
        vg.zhongzhi.x = 1000;
        vg.zhongzhi.y = 1000;
        vg.has_gate = true;
        vg.gate_a.x = 400;
        vg.gate_a.y = 1000;
        vg.gate_b.x = 1600;
        vg.gate_b.y = 1000;

        ReelRegionTracker tracker(makeConfig());
        long long now = 20000;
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
        expect(leave_count == 0, "moving without crossing emits no leave");
    }

    // 12) 未配置感应线（has_gate=false）：跨过 zhongzhi 也不发 leave
    {
        ReelRegionTracker tracker(makeConfig());
        long long now = 30000;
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
        expect(leave_count == 0, "no gate configured emits no leave");
    }

    // 13) 未跨线的丢帧：轨迹保持原位，无标记无事件
    {
        ReelRegionTracker tracker(makeConfig());
        long long now = 40000;
        std::vector<ReelEnterEvent> events;
        ReelEnterDebug dbg;
        tracker.update(1, "inside", 1, {makeBox(600, 600)}, gate, now, &events, &dbg);
        now += 100;
        events.clear();
        tracker.update(1, "inside", 1, {}, gate, now, &events, &dbg,
                       {makeBox(650, 650)});
        expect(dbg.left_count == 0 && events.empty(),
               "track miss without crossing -> no marker");
    }

    // 14) leave 之后的后续帧：出界框仍可见也不再发 leave、不再画红框
    {
        ReelEventGate vg;
        vg.has_axis = true;
        vg.qishi.x = 1000;
        vg.qishi.y = 0;
        vg.zhongzhi.x = 1000;
        vg.zhongzhi.y = 1000;
        vg.has_gate = true;
        vg.gate_a.x = 400;
        vg.gate_a.y = 1000;
        vg.gate_b.x = 1600;
        vg.gate_b.y = 1000;

        ReelRegionTracker tracker(makeConfig());
        long long now = 45000;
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

        // leave 已在 ys=1000 的跨线帧发出；此后区域框/出界框都不再有事件与红框
        now += 100;
        events.clear();
        tracker.update(1, "inside", 1, {}, vg, now, &events, &dbg,
                       {makeBox(1000, 1300)});
        expect(events.empty() && dbg.left_count == 0,
               "after leave: later raw frames emit nothing");

        now += 100;
        events.clear();
        tracker.update(1, "inside", 1, {}, vg, now, &events, &dbg,
                       {makeBox(1000, 1450)});
        expect(events.empty() && dbg.left_count == 0,
               "after leave: raw frames keep emitting nothing");
    }

    // 15) 出界框跨线离开：上一帧区域内 -> 本帧区域框为空、只有出界 raw 框，
    //     运动线段跨过出口感应线 -> 1 条 leave + 本帧红框（现场 camera2 形态）
    {
        ReelEventGate vg;
        vg.has_axis = true;
        vg.qishi.x = 1000;
        vg.qishi.y = 0;
        vg.zhongzhi.x = 1000;
        vg.zhongzhi.y = 1000;
        vg.has_gate = true;
        vg.gate_a.x = 400;
        vg.gate_a.y = 1000;
        vg.gate_b.x = 1600;
        vg.gate_b.y = 1000;

        ReelRegionTracker tracker(makeConfig());
        long long now = 50000;
        std::vector<ReelEnterEvent> events;
        ReelEnterDebug dbg;
        tracker.update(2, "inside", 1, {makeBox(1000, 900)}, vg, now, &events,
                       &dbg);
        expect(events.empty() && dbg.baseline, "raw-cross: baseline before exit");

        // 本帧卷已出 ROI（区域框消失），raw 池里仍有出界框且已跨过感应线
        now += 100;
        events.clear();
        tracker.update(2, "inside", 1, {}, vg, now, &events, &dbg,
                       {makeBox(1000, 1040)});
        int leave_count = 0;
        ReelEnterEvent leave_ev;
        for (const auto &ev : events) {
            if (ev.type == "leave") {
                leave_count++;
                leave_ev = ev;
            }
        }
        expect(leave_count == 1 && leave_ev.camera_id == 2 &&
                   leave_ev.roi_id == "inside" && leave_ev.liuzhi_id == 1 &&
                   leave_ev.y == 1040,
               "raw-cross: exited box crossing gate emits one leave");
        expect(dbg.left_count == 1 && dbg.left_visible.size() == 1 &&
                   dbg.left_visible[0].y == 1040,
               "raw-cross: leave frame draws red box on exited box");
        expect(dbg.motion.size() == 1 && dbg.motion[0].crossed &&
                   dbg.motion[0].from.y == 900 && dbg.motion[0].to.y == 1040,
               "raw-cross: motion segment recorded as crossed");

        // 后续帧出界框仍可见：轨迹已丢弃，不再发 leave、不再画红框
        now += 100;
        events.clear();
        tracker.update(2, "inside", 1, {}, vg, now, &events, &dbg,
                       {makeBox(1000, 1180)});
        leave_count = 0;
        for (const auto &ev : events) {
            if (ev.type == "leave") leave_count++;
        }
        expect(leave_count == 0 && dbg.left_count == 0,
               "raw-cross: later frames emit nothing further");
    }

    // 16) 出界框未跨线：不发 leave，轨迹保持原位不被劫持
    {
        ReelEventGate vg;
        vg.has_axis = true;
        vg.qishi.x = 1000;
        vg.qishi.y = 0;
        vg.zhongzhi.x = 1000;
        vg.zhongzhi.y = 1000;
        vg.has_gate = true;
        vg.gate_a.x = 400;
        vg.gate_a.y = 1000;
        vg.gate_b.x = 1600;
        vg.gate_b.y = 1000;

        ReelRegionTracker tracker(makeConfig());
        long long now = 60000;
        std::vector<ReelEnterEvent> events;
        ReelEnterDebug dbg;
        tracker.update(1, "inside", 1, {makeBox(1000, 700)}, vg, now, &events,
                       &dbg);

        // 出界框在感应线同侧（线段未跨线）
        now += 100;
        events.clear();
        tracker.update(1, "inside", 1, {}, vg, now, &events, &dbg,
                       {makeBox(1000, 840)});
        int leave_count = 0;
        for (const auto &ev : events) {
            if (ev.type == "leave") leave_count++;
        }
        expect(leave_count == 0 && events.empty(),
               "raw-nocross: exited box without crossing emits nothing");

        // 轨迹保持原位：下一帧原位置的区域内框仍能匹配上
        now += 100;
        events.clear();
        tracker.update(1, "inside", 1, {makeBox(1010, 700)}, vg, now, &events,
                       &dbg);
        expect(events.empty() && dbg.tracked_count == 1,
               "raw-nocross: track not hijacked, region rematch works");
    }

    // 17) 出界框不参与 enter：区域内为空时，raw 里靠近 qishi 的框不发 enter
    {
        ReelEventGate vg;
        vg.has_axis = true;
        vg.qishi.x = 1000;
        vg.qishi.y = 0;
        vg.zhongzhi.x = 1000;
        vg.zhongzhi.y = 1000;
        vg.has_gate = true;
        vg.gate_a.x = 400;
        vg.gate_a.y = 1000;
        vg.gate_b.x = 1600;
        vg.gate_b.y = 1000;

        ReelRegionTracker tracker(makeConfig());
        long long now = 70000;
        std::vector<ReelEnterEvent> events;
        ReelEnterDebug dbg;
        tracker.update(1, "inside", 1, {}, vg, now, &events, &dbg);  // 空基线
        now += 100;
        events.clear();
        tracker.update(1, "inside", 1, {}, vg, now, &events, &dbg,
                       {makeBox(1000, 100)});
        expect(events.empty() && !dbg.has_event && dbg.new_count == 0,
               "raw box near qishi never triggers enter");
    }

    // 18) 线段跨过 gate 但本帧中心仍在区域多边形内 -> 不发 leave
    //     三角形多边形把 gate 段包在内部：中心始终在多边形内，即使运动
    //     线段与 gate 段相交（旧侧别判定会发，新"中心出区"判定不发）
    {
        ReelEventGate vg;
        vg.has_axis = true;
        vg.qishi.x = 1000;
        vg.qishi.y = 0;
        vg.zhongzhi.x = 1000;
        vg.zhongzhi.y = 1000;
        vg.has_gate = true;
        vg.gate_a.x = 400;
        vg.gate_a.y = 1000;
        vg.gate_b.x = 1600;
        vg.gate_b.y = 1000;
        vg.contour = {{0, 0}, {2000, 0}, {1000, 2000}};

        ReelRegionTracker tracker(makeConfig());
        long long now = 80000;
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
               "crossing gate inside polygon emits no leave");
    }

    // 19) leave 后同卷中心抖回区内再出去 -> 只发一次（leave 位置缓存）
    {
        ReelEventGate vg;
        vg.has_axis = true;
        vg.qishi.x = 1000;
        vg.qishi.y = 0;
        vg.zhongzhi.x = 1000;
        vg.zhongzhi.y = 1000;
        vg.has_gate = true;
        vg.gate_a.x = 400;
        vg.gate_a.y = 1000;
        vg.gate_b.x = 1600;
        vg.gate_b.y = 1000;

        ReelRegionTracker tracker(makeConfig());
        long long now = 90000;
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
               "wobble-back after leave emits no second leave");
    }

    // 20) A 卷 leave 后，正常在跟的 B 卷仍能自己发 leave（防串卷）
    {
        ReelEventGate vg;
        vg.has_axis = true;
        vg.qishi.x = 1000;
        vg.qishi.y = 0;
        vg.zhongzhi.x = 1000;
        vg.zhongzhi.y = 1000;
        vg.has_gate = true;
        vg.gate_a.x = 400;
        vg.gate_a.y = 1000;
        vg.gate_b.x = 1600;
        vg.gate_b.y = 1000;

        ReelRegionTracker tracker(makeConfig());
        long long now = 100000;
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
               "follower reel still fires its own leave after lead reel");
    }

    std::printf("\n%s (%d failure(s))\n", g_failed == 0 ? "ALL PASS" : "FAILED",
                g_failed);
    return g_failed == 0 ? 0 : 1;
}
