#pragma once

#include "reel_types.h"
#include "reel_infer.h"
#include "reel_track_dll.h"

#include <functional>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace JHDeepCore {
namespace Pipeline {

// 盘卷出生事件的精简信息（DLL 层补时间戳后转成 C ABI 结构体 ReelBirthEvent）。
// 出生帧即首次被判为工位 1/2 正常盘卷的那一帧，坐标与输出框同源。
struct ReelBirthEventInfo {
    long long reel_id = 0;    // 20261106007
    int order_number = 0;     // 当天序号，与输出框 order_number 一致
    int station_number = 1;   // 1 / 2
    int x = 0;                // 出生帧中心点
    int y = 0;
    int width = 0;
    int height = 0;
};

// 盘卷离开事件的精简信息（DLL 层补时间戳后转成 C ABI 结构体 ReelLeaveEvent）。
struct ReelLeaveEventInfo {
    long long reel_id = 0;    // 20261104007
    int station_number = 0;   // 1 / 2 / 0 未知
    int x = 0;                // 离开瞬间的中心点
    int y = 0;
    int width = 0;
    int height = 0;
};

// 盘卷位置快照的精简信息（DLL 层补时间戳后转成 C ABI 结构体 ReelPositionEvent）。
// 每帧一份全量：存在区 + 离开区所有已带号的在跟盘卷，与输出框逐条同源。
struct ReelPositionInfo {
    long long reel_id = 0;    // 20261106007
    int order_number = 0;     // 当天序号
    int station_number = 1;   // 1 / 2
    int region = 0;           // 0=存在区, 1=离开区
    int x = 0;                // 本帧中心点
    int y = 0;
    int width = 0;
    int height = 0;
};

// 盘卷出口单帧跟踪（旧 DLL `MV_SDK_ReelExportTargetTrack_Detect_2_Impl`
// 的迁移，C# P/Invoke 直调路径的算法核心）。
//
// 迁移约定：
// - 业务规则、分支、输出字段与旧版一致；输入输出直接使用 ABI 结构体。
//   推理层自 2026-09-01 起切换为 ai_platform 统一推理（标准 letterbox，
//   检测框坐标与旧版存在合理偏差，已确认接受），模型需配套同名 YAML
//   （见 reel_infer.h）。
// - 旧版 Detect_2_Impl 函数内 static 的报警跟踪状态
//   （g_prev_station_one/two_real_state、g_prev_reels）移到实例成员；
//   DLL 线上单路相机，单实例使用，重新 Init/Destroy 时状态复位。
// - 3 通道输入时 src_image 包裹调用方缓冲区，绘制结果会原地修改
//   调用方位图数据（旧版行为，见 reel_track_dll.h 说明）。
// - 旧版死代码不迁移：change_state 跳变消抖计算（算完从未使用）、
//   right_filter_points 新进入盘卷统计（仅用于 cout）。
class ReelTrackPipeline {
  public:
    // 出生赋号回调：date=YYYYMMDD，seq=当天序号。DLL 层用它把计数落盘，
    // 保证进程重启后同一天不回退到 _001。
    using ReelIdCallback = std::function<void(const std::string& date, int seq)>;

    static constexpr int kDefaultMaxMissedExistFrames = 2;

    explicit ReelTrackPipeline(
        int max_missed_exist_frames = kDefaultMaxMissedExistFrames)
        : max_missed_exist_frames_(max_missed_exist_frames) {}
    ~ReelTrackPipeline() = default;

    // model_path 需配套同名 YAML（task_type: detection 等，见 reel_infer.h）
    // on_reel_id_assigned 可为空：为空时只做内存内赋号（不持久化）。
    bool init(const std::string& model_path, bool use_gpu,
              ReelIdCallback on_reel_id_assigned = nullptr);
    bool valid() const { return detector_ && detector_->valid(); }

    // 单帧跟踪：src_image 为输入图（会被绘制结果）；
    // 返回 false 表示内部错误（模型未初始化等），output_params 不保证有效。
    bool detect(cv::Mat& src_image,
                const InputParamsReelExportTargetTrack& input_params,
                OutputResultReelExportTargetTrack* output_params);

    // 恢复当天已用序号（跨进程重启）。date 为空或非当天时不做处理，
    // 首次赋号会按"跨天"逻辑从 1 开始。
    void seedReelOrder(const std::string& date, int seq);

    // 最近一次出生（第一次定位到正常盘卷）盘卷的唯一值 YYYYMMDDNNN（纯数字）；
    // 尚无出生时为空串。供 DLL 接口 MV_SDK_GetLastReelId 取用。
    const std::string& lastReelId() const { return last_reel_id_; }
    // 同上，数值形式（long long）；尚无出生时为 0。
    long long lastReelIdValue() const { return last_reel_id_value_; }

    // 取走本帧产生的盘卷出生事件（取走后内部清空）。每个出生的正常盘卷一条，
    // 同帧多卷互不覆盖；异常卷、回退卷不产生事件。
    std::vector<ReelBirthEventInfo> takeBirthEvents();

    // 取走本帧产生的盘卷离开事件（取走后内部清空）。
    std::vector<ReelLeaveEventInfo> takeLeaveEvents();

    // 取走本帧的位置快照（取走后内部清空）：存在区 + 离开区所有已带号的
    // 在跟盘卷，与 output_params 的框逐条同源；DLL 层补时间戳后转成 C ABI。
    std::vector<ReelPositionInfo> takePositions();

    // 最近一帧的绘制摘要（仅在标签内容变化时由 DLL 写日志）。
    const std::string& lastDrawSummary() const { return last_draw_summary_; }

    // Per-frame diagnostics only; no changes to alarm or tracking decisions.
    const std::vector<std::string>& lastAbnormalLogs() const
    {
        return last_abnormal_logs_;
    }

  private:
    // 出生赋号：当天自增序号写入 box.order_number，并更新 last_reel_id_。
    void assignNewReelOrder(reelBoxMatch& box);
    // 序号 -> 完整 ID（YYYYMMDDNNN，纯数字）；跨进程重启后老卷无记录时按当天日期兜底。
    std::string reelIdText(int order) const;
    // 序号 -> 数值形式的 ID；无效返回 0。
    long long reelIdValue(int order) const;

    std::unique_ptr<ReelDetector> detector_;
    // 异常卷边缘触发报警的跨帧状态（旧版函数内 static）
    int prev_station_one_real_state_ = 0;
    int prev_station_two_real_state_ = 0;
    std::vector<std::pair<int, int>> prev_reels_;  // (中心x, 出生工位)
    // 丢帧续跟：最近一次非空的存在区框 + 连续未检测到的处理帧数。
    // C# 回传的上一帧为空且漏帧数未超过配置上限时，使用记忆框续跟。
    std::vector<reelBoxMatch> last_exist_boxes_;
    int missed_exist_frames_ = 0;
    const int max_missed_exist_frames_;  // 0 表示关闭丢帧续跟
    static constexpr int kBridgeMatchY = 30;         // 桥接匹配 y 阈值（px）
    static constexpr int kBridgeMatchX = 50;         // 桥接匹配 x 阈值（px）
    // 盘卷唯一值（日期 + 当天序号）跟踪状态
    int reel_order_counter_ = 0;   // 当天已赋序号计数（跨天重置）
    std::string reel_id_date_;     // 当前日期 YYYYMMDD（用于跨天检测）
    std::string last_reel_id_;     // 最近一次出生的完整唯一值（纯数字）
    long long last_reel_id_value_ = 0;  // 最近一次出生的数值形式
    std::vector<std::string> reel_ids_;  // 序号-1 -> 完整 ID（仅当天，用于图上标注）
    ReelIdCallback on_reel_id_assigned_;  // 赋号成功后通知（DLL 落盘）
    // 盘卷离开事件
    std::set<long long> reported_leave_ids_;  // 已产生过离开事件的盘卷号（去重）
    std::vector<ReelLeaveEventInfo> leave_events_;  // 本帧待取走的事件
    // 盘卷出生事件（本帧待取走，DLL 层补时间戳后入队）
    std::vector<ReelBirthEventInfo> birth_events_;
    // 盘卷位置快照（本帧全量，DLL 层补时间戳后转成 C ABI）
    std::vector<ReelPositionInfo> positions_;
    std::string last_draw_summary_;  // 绘制摘要（标签变化时 DLL 记日志）
    std::vector<std::string> last_abnormal_logs_;
};

} // namespace Pipeline
} // namespace JHDeepCore
