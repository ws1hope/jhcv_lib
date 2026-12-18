#include "huaxin_pipeline.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace JHDeepCore {
namespace Pipeline {

HuaxinPipeline::HuaxinPipeline(const HuaxinServerConfig& config)
    : config_(config)
{
    int dev_id = (config_.device == "cuda" || config_.device == "gpu") ? 0 : -1;

    det1_ = std::make_unique<Detector>(config_.det1_model, "", dev_id);
    std::cout << "[OK] Huaxin det1 model loaded: " << config_.det1_model << std::endl;

    det2_ = std::make_unique<Detector>(config_.det2_model, "", dev_id);
    std::cout << "[OK] Huaxin det2 model loaded: " << config_.det2_model << std::endl;

    warmup();
}

HuaxinPipelineResult HuaxinPipeline::process(const cv::Mat& image,
                                             const std::string& station_id,
                                             const cv::Rect& prev_track_bbox,
                                             bool verbose)
{
    HuaxinPipelineResult result;

    // 按 station_id 选定当前工位的有效检测范围多边形（无匹配则空，表示不过滤）
    active_roi_poly_.clear();
    for (const auto& vr : config_.valid_rois) {
        if (vr.station_id == station_id) {
            for (const auto& p : vr.points) {
                active_roi_poly_.push_back(cv::Point(p[0], p[1]));
            }
            break;
        }
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    auto finish = [&]() {
        auto t1 = std::chrono::high_resolution_clock::now();
        result.inference_time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        result.annotated_image = createAnnotatedImage(image, result);
        return result;
    };

    // ---- 第一个检测模型 ----
    std::vector<cv::Mat> det1_imgs = {image};
    std::vector<DetectionResult> det1_results;
    det1_->process(det1_imgs, det1_results);
    DetectionResult det1_result = det1_results.empty() ? DetectionResult{} : det1_results[0];

    std::vector<Detection> dets1 = det1_result.detections;
    result.det1_detections = dets1;

    if (verbose) {
        std::cout << "[DEBUG] det1 detections: " << dets1.size() << std::endl;
        for (int i = 0; i < (int)dets1.size(); i++) {
            const auto& d = dets1[i];
            std::cout << "  det1[" << i << "] class=" << d.class_name
                 << " conf=" << d.confidence
                 << " bbox=(" << d.bbox.x << "," << d.bbox.y
                 << "," << d.bbox.width << "," << d.bbox.height
                 << ")" << std::endl;
        }
    }

    // ---- 选定跟踪目标 ----
    const bool has_prev_track = prev_track_bbox.area() > 0;
    int selected = -1;

    if (has_prev_track) {
        // 已有跟踪目标：按中心距离最近且不超过 motion_max_jump_px 匹配
        const cv::Point2f prev_center(
            prev_track_bbox.x + prev_track_bbox.width / 2.0f,
            prev_track_bbox.y + prev_track_bbox.height / 2.0f);
        const float max_dist = static_cast<float>(std::max(1, config_.motion_max_jump_px));
        float best_dist = 0.0f;

        for (int i = 0; i < (int)dets1.size(); i++) {
            const auto& b = dets1[i].bbox;
            const cv::Point2f c(b.x + b.width / 2.0f, b.y + b.height / 2.0f);
            const float dx = c.x - prev_center.x;
            const float dy = c.y - prev_center.y;
            const float dist = std::sqrt(dx * dx + dy * dy);
            if (dist <= max_dist && (selected < 0 || dist < best_dist)) {
                selected = i;
                best_dist = dist;
            }
        }

        if (selected < 0) {
            // 上一帧跟踪目标在本帧 det1 中丢失，本帧按消失处理，不切换新目标
            result.track_lost = true;
            result.failure_reason = "NO_LABEL";
            if (verbose) {
                std::cout << "[DEBUG] tracked target lost in det1" << std::endl;
            }
            return finish();
        }

        if (verbose) {
            std::cout << "[DEBUG] continue tracked det1[" << selected << "]"
                      << " dist=" << best_dist << std::endl;
        }
    } else {
        // 当前没有跟踪目标：从蓝色有效检测范围内取最左框捕获
        for (int i = 0; i < (int)dets1.size(); i++) {
            const auto& b = dets1[i].bbox;
            if ((int)active_roi_poly_.size() >= 3) {
                cv::Point2f center(b.x + b.width / 2.0f, b.y + b.height / 2.0f);
                if (cv::pointPolygonTest(active_roi_poly_, center, false) < 0) {
                    continue;
                }
            }
            if (selected < 0 || b.x < dets1[selected].bbox.x) {
                selected = i;
            }
        }

        if (selected < 0) {
            result.failure_reason = "NO_LABEL";
            if (verbose) {
                std::cout << "[DEBUG] no det1 target inside valid_roi" << std::endl;
            }
            return finish();
        }

        if (verbose) {
            std::cout << "[DEBUG] acquired det1[" << selected << "]" << std::endl;
        }
    }

    const Detection& sel = dets1[selected];
    cv::Rect roi = InferHelper::safeROI(
        sel.bbox.x, sel.bbox.y, sel.bbox.width, sel.bbox.height,
        image.cols, image.rows);
    if (roi.area() <= 0) {
        if (has_prev_track) {
            result.track_lost = true;
        }
        result.failure_reason = "NO_LABEL";
        return finish();
    }

    result.tracked_index = selected;
    result.tracked_det_bbox = sel.bbox;
    result.tracked_roi = roi;

    if (verbose) {
        std::cout << "  tracked det1[" << selected << "] roi=(" << roi.x << "," << roi.y
                  << "," << roi.width << "," << roi.height << ")" << std::endl;
    }

    // ---- 第二个检测模型：跟踪目标裁剪送检 ----
    cv::Mat crop = image(roi).clone();
    if (crop.channels() == 1) {
        cv::Mat crop_bgr;
        cv::cvtColor(crop, crop_bgr, cv::COLOR_GRAY2BGR);
        crop = crop_bgr;
    }

    std::vector<cv::Mat> det2_imgs = {crop};
    std::vector<DetectionResult> det2_results;
    det2_->process(det2_imgs, det2_results);

    DetectionResult det2_result = det2_results.empty() ? DetectionResult{} : det2_results[0];

    // 按从左到右排序，拼接结果符合阅读顺序
    std::vector<Detection> dets2 = det2_result.detections;
    std::sort(dets2.begin(), dets2.end(),
        [](const Detection& a, const Detection& b) {
            return a.bbox.x < b.bbox.x;
        });

    if (verbose) {
        std::cout << "[DEBUG] det2 detections: " << dets2.size() << std::endl;
    }

    std::string all_results;
    for (int i = 0; i < (int)dets2.size(); i++) {
        const auto& d = dets2[i];

        if (verbose) {
            std::cout << "  det2[" << i << "] class=" << d.class_name
                 << " conf=" << d.confidence
                 << " bbox=(" << d.bbox.x << "," << d.bbox.y
                 << "," << d.bbox.width << "," << d.bbox.height
                 << ")" << std::endl;
        }

        HuaxinDet2Target tgt;
        tgt.bbox_on_src = cv::Rect(d.bbox.x + roi.x, d.bbox.y + roi.y,
                                   d.bbox.width, d.bbox.height);
        tgt.class_name = d.class_name;
        tgt.confidence = d.confidence;
        result.det2_targets.push_back(tgt);

        all_results += d.class_name;
    }

    result.all_results = all_results;
    if (result.all_results.empty()) {
        result.failure_reason = "NO_LABEL";
    }
    return finish();
}

cv::Mat HuaxinPipeline::createAnnotatedImage(
    const cv::Mat& src_img,
    const HuaxinPipelineResult& result)
{
    cv::Mat annotated = src_img.clone();

    // 有效检测范围多边形：蓝色线绘制
    if ((int)active_roi_poly_.size() >= 3) {
        cv::polylines(annotated, active_roi_poly_, true, cv::Scalar(255, 0, 0), 4);
    }

    // 第一个检测模型：跟踪目标框为绿色，其余为红色，左上角写置信度
    for (int i = 0; i < (int)result.det1_detections.size(); i++) {
        const auto& d = result.det1_detections[i];
        bool is_tracked = (i == result.tracked_index);
        cv::Scalar color = is_tracked ? cv::Scalar(0, 255, 0)   // 绿色
                                      : cv::Scalar(0, 0, 255);  // 红色
        cv::rectangle(annotated, d.bbox, color, 4);

        // 框的中心点，与框同色
        cv::Point center(d.bbox.x + d.bbox.width / 2, d.bbox.y + d.bbox.height / 2);
        cv::circle(annotated, center, 8, color, -1);

        std::string label = cv::format("%.2f", d.confidence);
        cv::putText(annotated, label,
                    cv::Point(d.bbox.x, d.bbox.y - 8),
                    cv::FONT_HERSHEY_SIMPLEX, 1.2, color, 3);
    }

    // 第二个检测模型：蓝色框，左上角写置信度
    for (const auto& t : result.det2_targets) {
        cv::rectangle(annotated, t.bbox_on_src, cv::Scalar(255, 0, 0), 4);

        std::string label = cv::format("%.2f", t.confidence);
        cv::putText(annotated, label,
                    cv::Point(t.bbox_on_src.x, t.bbox_on_src.y - 8),
                    cv::FONT_HERSHEY_SIMPLEX, 1.2, cv::Scalar(255, 0, 0), 3);
    }

    // 最终识别结果写在原图左上角，红色字
    if (!result.all_results.empty()) {
        cv::putText(annotated, result.all_results, cv::Point(10, 120),
                    cv::FONT_HERSHEY_SIMPLEX, 4.0, cv::Scalar(0, 0, 255), 8);
    }

    return annotated;
}

void HuaxinPipeline::warmup()
{
    std::cout << "[INFO] Warming up huaxin models (10 iterations)..." << std::endl;
    std::vector<cv::Mat> dummy = {cv::Mat(640, 640, CV_8UC3, cv::Scalar(0, 0, 0))};

    for (int i = 0; i < 10; i++) {
        std::vector<DetectionResult> det1_results;
        det1_->process(dummy, det1_results);
    }
    std::cout << "[OK] Det1 warmed up (10 iterations)" << std::endl;

    for (int i = 0; i < 10; i++) {
        std::vector<DetectionResult> det2_results;
        det2_->process(dummy, det2_results);
    }
    std::cout << "[OK] Det2 warmed up (10 iterations)" << std::endl;
}

} // namespace Pipeline
} // namespace JHDeepCore
