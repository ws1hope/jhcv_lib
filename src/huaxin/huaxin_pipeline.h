#pragma once

#include <string>
#include <vector>
#include <memory>
#include <opencv2/opencv.hpp>
#include "JHDeepCore.h"
#include "file_utils.h"
#include "infer_utils.h"

namespace JHDeepCore {
namespace Pipeline {

// 第二个检测模型的目标（bbox 已映射回原图坐标）
struct HuaxinDet2Target {
    cv::Rect bbox_on_src;     // 在原图上的 ROI
    std::string class_name;
    float confidence;
};

// 单图 pipeline 结果
struct HuaxinPipelineResult {
    std::vector<Detection> det1_detections;   // 第一个检测模型的全部输出框
    int tracked_index = -1;                   // 送入第二个模型的跟踪目标在 det1_detections 中的下标
    cv::Rect tracked_det_bbox;                // 跟踪目标的 det1 原始 bbox（用于跨帧匹配）
    cv::Rect tracked_roi;                     // 跟踪目标裁剪区域（safeROI，原图坐标）
    bool track_lost = false;                  // 上一帧跟踪目标本帧在 det1 中未匹配到
    std::vector<HuaxinDet2Target> det2_targets; // 第二个检测模型的输出（已映射回原图）
    std::string all_results;                  // 铸坯端面识别结果（det2 类别名从左到右拼接）
    std::string failure_reason;               // 无结果时的 NG 原因码（如 NO_LABEL），有结果时为空
    cv::Mat annotated_image;                  // 画框 + 文字的结果图
    double inference_time_ms = 0.0;           // 纯模型推理耗时（det1 + det2）
};

// 目标检测 -> 跟踪目标裁剪 -> 第二个目标检测
class HuaxinPipeline {
public:
    explicit HuaxinPipeline(const HuaxinServerConfig& config);

    // station_id 用于从 config 中选定对应工位的有效检测范围多边形；
    // prev_track_bbox 非空时优先按中心距离匹配上一帧跟踪目标，
    // 为空时从有效检测范围（蓝色区域）内取最左 det1 框捕获新目标。
    HuaxinPipelineResult process(const cv::Mat& image,
                                 const std::string& station_id,
                                 const cv::Rect& prev_track_bbox = cv::Rect(),
                                 bool verbose = false);

private:
    void warmup();
    cv::Mat createAnnotatedImage(
        const cv::Mat& src_img,
        const HuaxinPipelineResult& result);

    std::unique_ptr<Detector> det1_;  // 第一个检测模型（定位）
    std::unique_ptr<Detector> det2_;  // 第二个检测模型（端面识别）
    HuaxinServerConfig config_;
    std::vector<cv::Point> active_roi_poly_;  // 当前工位生效的有效检测范围多边形（空则不过滤）
};

} // namespace Pipeline
} // namespace JHDeepCore
