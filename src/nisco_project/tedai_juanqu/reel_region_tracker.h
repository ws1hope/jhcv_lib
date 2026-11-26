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
// 未配置（点数不足 2）时 has_axis=false，回退为"新出现即进入"。
// 出口感应线（gate_a/gate_b）：过 zhongzhi、垂直于 qishi->zhongzhi 轴的线段，
// 由调用方按 ROI 多边形尺寸推导；has_gate=false 时不做跨线离开判定。
// contour：区域多边形顶点（leave 的"本帧中心已出区域"判定用），未配置时
// 退化为只看跨线。
struct ReelEventGate {
    bool has_axis = false;
    ReelPoint qishi;
    ReelPoint zhongzhi;
    bool has_gate = false;
    ReelPoint gate_a;
    ReelPoint gate_b;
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
        RULE_DIST = 1,     // 到 qishi 距离命中
        RULE_FALLBACK = 3  // 未配置起终点，新出现即进入
    };

    bool baseline = false;       // 本次是否只建基线
    bool has_event = false;
    int new_count = 0;           // 未匹配上的新框数
    int tracked_count = 0;       // 匹配上的老框数
    int dup_count = 0;           // 被去重缓存拦下的新框数
    int left_count = 0;            // 本帧 leave 触发框数（仅触发帧）
    std::vector<ReelRect> left_visible;  // 红框列表：leave 触发帧的框（跨线/出界框）
    std::vector<ReelMotionSeg> motion;   // 各匹配轨迹的运动线段（上一帧->本帧）
    Rule rule = RULE_NONE;
    double distance = 0.0;       // 上报框到 qishi 的距离
    ReelRect box;                // 上报的框（像素坐标）
    std::string event_id;
    ReelEventGate gate;
    std::vector<ReelRect> rejected;    // 未通过入口判定的新框
    std::vector<ReelRect> duplicated;  // 被去重缓存拦下的新框
};

// 盘卷进入区域跟踪器（跨请求状态）。
//
// 判定流程（每个 camera + liuzhi_id）：
//  1. 本帧框与上次请求的框做一对一最近邻匹配（中心距离 < match_radius_px）
//  2. 离开判定：匹配成功的"上一帧中心->本帧中心"线段与出口感应线有交点，
//     且本帧中心已出区域多边形（contour 未配置时退化为只看跨线）
//     -> 发 1 条 leave（每卷只发一次）并丢弃轨迹，触发帧在该框上画一次
//     红框（debug.left_visible），不做持续红框标注
//  3. 出界 raw 框（中心已出多边形）参与轨迹匹配：上一帧区域内 -> 本帧
//     出界框是 leave 的主要触发路径；未跨线的匹配按丢帧处理（轨迹保持
//     原位），防止被出界框劫持；出界框不参与 enter、不生成新轨迹
//  4. 未匹配的区域框视为"新卷"，先按最近 dedup_frames 次已上报位置去重
//  5. 入口判定：到 qishi 距离 < entry_radius_px
//     （未配置 qishi/zhongzhi 时退化为"新出现即进入"）；
//     候选中取到 qishi 距离最小的一个，每相机每区域每次请求最多 1 条 enter
//  6. leave 位置缓存：leave 后 dedup_frames 次请求内，距最近 leave 位置
//     match_radius_px 内的区域新框不建轨迹（刚离开的卷中心抖回区内时
//     不会二次发 leave）
//  7. 若该相机首次参与请求，或距上次超过 track_timeout_ms，只建立基线
class ReelRegionTracker {
  public:
    explicit ReelRegionTracker(const TedaiJuanquEventConfig &config);

    // 每次请求、每个相机调用一次；产生的事件追加到 events（enter 每区域最多
    // 1 条，leave 每轨迹最多 1 条）。raw_boxes 为出界 raw 检测框，由 pipeline
    // 预先过滤：仅含中心在本区域多边形外的框。它参与轨迹匹配以触发跨线
    // 离开（上一帧区域内 -> 本帧出界框且运动线段跨过出口感应线时发 leave
    // 并在本帧画红框）；出界框不参与 enter 判定、不生成新轨迹；未跨线的
    // 匹配按丢帧处理，防止劫持轨迹。
    // debug 非空时填充本次判定明细（供结果图标注）。
    void update(int camera_id, const std::string &roi_id, int liuzhi_id,
                const std::vector<ReelRect> &boxes, const ReelEventGate &gate,
                long long now_ms, std::vector<ReelEnterEvent> *events,
                ReelEnterDebug *debug = nullptr,
                const std::vector<ReelRect> &raw_boxes = {});

    void reset();

  private:
    struct Track {
        ReelRect box;
        int missed = 0;
    };
    struct Reported {
        int x = 0;
        int y = 0;
        int seq = 0;
    };
    struct State {
        std::vector<Track> tracks;
        std::vector<Reported> reported;
        std::vector<Reported> left_reported;  // 最近 leave 位置（防同卷抖回区内二次发 leave）
        long long last_ms = 0;
        int seq = 0;
    };

    // 返回 true 表示该框满足入口条件；同时给出距离与命中规则
    bool entryTest(const ReelRect &box, const ReelEventGate &gate,
                   double *distance, ReelEnterDebug::Rule *rule) const;

    TedaiJuanquEventConfig config_;
    std::map<std::pair<int, int>, State> states_;  // (camera_id, liuzhi_id)
};

// 生成 evt-<UUID v4> 字符串
std::string makeReelEventId();

} // namespace Pipeline
} // namespace JHDeepCore
