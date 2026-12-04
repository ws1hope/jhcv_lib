#pragma once

#include "file_utils.h"
#include "reel_types.h"

#include <map>
#include <string>
#include <utility>
#include <vector>

namespace JHDeepCore {
namespace Pipeline {

// 单个区域的入口判定信息：qishi/zhongzhi 为 ROI 配置里的起点/终点。
// 未配置（点数不足 2）时 has_axis=false，不发 enter。
// 出口感应线（gate_a/gate_b）：与 zhongzhi 近似共线的 contour 边，
// 由调用方按 ROI 多边形推导，leave 跨线判定用；has_gate=false 不做跨线离开。
// 入口感应线（entry_gate_a/entry_gate_b）：与 qishi 近似共线的 contour 边，
// enter 跨线判定用；has_entry_gate=false 不发 enter。
// contour：区域多边形顶点（leave 的"本帧中心已出区域"判定用）。
struct ReelEventGate {
    bool has_axis = false;
    ReelPoint qishi;
    ReelPoint zhongzhi;
    bool has_gate = false;            // 出口感应线（leave）
    ReelPoint gate_a;
    ReelPoint gate_b;
    bool has_entry_gate = false;      // 入口感应线（enter）
    ReelPoint entry_gate_a;
    ReelPoint entry_gate_b;
    std::vector<ReelPoint> contour;
};

// 单次 update 的判定明细（仅用于结果图调试标注，不影响业务输出）
struct ReelMotionSeg {
    ReelPoint from;        // 上一帧中心
    ReelPoint to;          // 本帧中心
    bool crossed = false;  // 该线段本次触发了 leave
};

struct ReelEnterDebug {
    enum Rule {
        RULE_NONE = 0,
        RULE_CROSS = 1,    // 命中入口跨线规则（cross 模式）
        RULE_APPEAR = 2,   // 区域内出现卷（appear 模式）
        RULE_CIRCLE = 3    // 圈内首次检出兜底（cross 模式，检测滞后的场景）
    };

    bool baseline = false;       // 本次是否只建基线
    bool has_event = false;
    int new_count = 0;           // 未匹配上的区域框数
    int tracked_count = 0;       // 匹配上的老框数
    int dup_count = 0;           // leave 后压线不建轨迹的框数
    int left_count = 0;          // 本帧 leave 触发框数（仅触发帧）
    std::vector<ReelRect> left_visible;  // 红框列表：leave 触发帧的框
    std::vector<ReelMotionSeg> motion;   // leave 匹配轨迹的运动线段
    Rule rule = RULE_NONE;
    double distance = 0.0;       // 上报框中心到 qishi 的距离（信息展示）
    ReelRect box;                // 上报的框（像素坐标）
    std::string event_id;
    ReelEventGate gate;
    std::vector<ReelRect> duplicated;  // 压在最近 leave 位置附近未建轨迹的框
    // 本次请求所有触发 enter 的框（多链模型下可能不止一个，用于结果图全量标注）
    std::vector<ReelRect> entered;
    std::vector<std::string> entered_ids;
};

// 盘卷进入区域跟踪器（跨请求状态）。
//
// enter（进入）判定，按调用方传入的 entry_mode 二选一：
//
// cross —— 入口圈出现即报（滚动线区域，cam1-4）：
//  以 qishi 为圆心、entry_radius_px 为半径取"入口圈"；每帧把圈内检测到的
//  卷位置（区域框 + 出界框，按中心落圈）与**多条轨迹链**做一对一就近配对
//  （每卷一条链、各自独立盖戳，多个卷同时在入口圈也互不干扰）：
//   1. 配上：本位置是中心在区域内的框（管线判定，与结果图蓝框一致）且该链
//      未盖戳 -> 报 1 条 enter 并盖该链的"已报"戳；戳在轨迹存续期间有效，
//      卷停在圈内多久（压线抖动）都不重复报；
//   2. 配对后剩余的位置 -> 新建链（起点在区域内且圈内 -> 立即报
//      rule=circle，检测滞后兜底；起点在区域外（滚近途中）-> 等滚进区域内
//      再报 rule=cross）；
//   3. 没配上的链：连续 max_missed 次没检出才断链释放（防圈内偶发漏检
//      导致重复报）；配对时"上一帧有检出"的链优先，陈旧链不抢新位置；
//   4. 内外判定直接信任管线区域归类（画蓝框/橙框的那套），不做边界侧别判断，
//      边界附近两者不会矛盾。
//  未配置 qishi 时不发 enter。
//
// appear —— 区域内出现卷即报（吊装/交接进区域、无跨边过程的工位）：
//  同上，但位置池取全部检测框（不限圈）：链未盖戳时一旦位置在区域内即报；
//  多个卷同时在区域里各有一条链、各自只报一次。
//  两种模式均与请求间隔无关：断档超过 track_timeout_ms 只重建 leave 轨迹，
//  enter 链仍按位置就近配对，卷还在则戳继续有效；无任何按时间的过期。
//
// leave（离开）判定 —— 出口感应线跨线（机制保持不变）：
//  1. 本帧框与上次请求的框做一对一最近邻匹配（中心距离 < match_radius_px）
//  2. 匹配的"上一帧中心->本帧中心"线段与出口感应线相交且本帧中心已出区域
//     多边形 -> 发 1 条 leave（每卷一次）并丢弃轨迹，触发帧画红框
//  3. 出界 raw 框（中心已出多边形）参与轨迹匹配以触发跨线离开；未跨线
//     按丢帧处理（轨迹保持原位），防止被出界框劫持
//  4. leave 位置缓存：leave 后 dedup_frames 次请求内，距最近 leave 位置
//     match_radius_px 内的区域新框不建轨迹（防同卷抖回二次 leave）
class ReelRegionTracker {
  public:
    explicit ReelRegionTracker(const TedaiJuanquEventConfig &config);

    // 每次请求、每个相机调用一次；产生的事件追加到 events（enter 每区域最多
    // 1 条，leave 每轨迹最多 1 条）。raw_boxes 为出界 raw 检测框（中心在区域
    // 多边形外的框），既参与 leave 的跨线匹配，也作为 enter 的卷位置来源。
    // entry_mode："cross"（默认）/ "appear"，其他值按 cross 处理。
    // entry_radius_px 为该相机生效的入口圈半径（每相机可单独配置，由调用方
    // 解析好后传入；<=0 时回退到全局默认，appear 模式不使用）。
    // debug 非空时填充本次判定明细（供结果图标注）。
    void update(int camera_id, const std::string &roi_id, int liuzhi_id,
                const std::vector<ReelRect> &boxes, const ReelEventGate &gate,
                long long now_ms, std::vector<ReelEnterEvent> *events,
                ReelEnterDebug *debug = nullptr,
                const std::vector<ReelRect> &raw_boxes = {},
                const std::string &entry_mode = "cross",
                int entry_radius_px = 0);

    void reset();

  private:
    // leave 用轨迹
    struct Track {
        ReelRect box;
        int missed = 0;
    };
    struct Reported {
        int x = 0;
        int y = 0;
        int seq = 0;
    };
    // enter 用轨迹链：一个入口圈/区域内可以同时有多条链（每个卷一条），
    // 每条链独立维护位置与"已报"戳，互不干扰。
    struct EntryChain {
        bool fired = false;   // 该卷已报戳：存续期间不再报
        int missed = 0;       // 连续没检出/没配上的帧数（<=max_missed 容忍）
        ReelRect last;        // 该卷最新位置（中心坐标）
    };
    struct State {
        std::vector<Track> tracks;
        std::vector<Reported> left_reported;  // 最近 leave 位置（防同卷抖回二次发 leave）
        long long last_ms = 0;
        int seq = 0;
        std::vector<EntryChain> chains;  // enter 轨迹链（多链，每卷一条）
    };

    // 入口链逐帧推进（多链）：构建位置池 -> 链与池一对一就近配对（"上一帧
    // 有检出"的链优先）-> 按模式判定触发 enter -> 剩余位置新建链。
    // cross 模式池取中心落在入口圈内的框；appear 模式池取全部框
    // （区域框记 inside、出界框记 outside，区域外起点滚进来时补报）。
    void updateEntryChain(int camera_id, const std::string &roi_id,
                          int liuzhi_id, const std::vector<ReelRect> &boxes,
                          const std::vector<ReelRect> &raw_boxes,
                          const ReelEventGate &gate,
                          const std::string &entry_mode, int entry_radius_px,
                          State &st, std::vector<ReelEnterEvent> *events,
                          ReelEnterDebug *debug);

    TedaiJuanquEventConfig config_;
    std::map<std::pair<int, int>, State> states_;  // (camera_id, liuzhi_id)
};

// 生成 evt-<UUID v4> 字符串
std::string makeReelEventId();

} // namespace Pipeline
} // namespace JHDeepCore
