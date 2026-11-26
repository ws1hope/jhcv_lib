#include "feigangcao_pipeline.h"

#include <algorithm>
#include <chrono>
#include <iostream>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace JHDeepCore {
namespace Pipeline {

FeigangcaoPipeline::FeigangcaoPipeline(const FeigangcaoServerConfig& config)
    : config_(config)
{
    int dev_id = (config_.device == "cuda" || config_.device == "gpu") ? 0 : -1;

    detector_ = std::make_unique<Detector>(config_.det_model, "", dev_id);
    std::cout << "[OK] Feigangcao det model loaded: " << config_.det_model << std::endl;

    ocr_ = std::make_unique<OCRRecognizer>(config_.ocr_model, config_.ocr_label,
                                           dev_id, "", config_.ocr_score_threshold);
    std::cout << "[OK] Feigangcao ocr model loaded: " << config_.ocr_model << std::endl;

    warmup();
}

FeigangcaoPipelineResult FeigangcaoPipeline::process(const cv::Mat& image,
                                                     const std::string& station_id,
                                                     bool verbose)
{
    FeigangcaoPipelineResult result;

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

    // ---- 定位模型 ----
    std::vector<cv::Mat> det_imgs = {image};
    std::vector<DetectionResult> det_results;
    detector_->process(det_imgs, det_results);
    DetectionResult det_result = det_results.empty() ? DetectionResult{} : det_results[0];

    const std::vector<Detection>& dets = det_result.detections;

    if (verbose) {
        std::cout << "[DEBUG] station=" << station_id
                  << " det detections: " << dets.size() << std::endl;
        for (int i = 0; i < (int)dets.size(); i++) {
            const auto& d = dets[i];
            std::cout << "  det[" << i << "] class=" << d.class_name
                      << " conf=" << d.confidence
                      << " bbox=(" << d.bbox.x << "," << d.bbox.y
                      << "," << d.bbox.width << "," << d.bbox.height
                      << ")" << std::endl;
        }
    }

    // 有效检测范围（当前工位 valid_roi 多边形）：先筛选中心点在范围内的框，
    // 再从候选框中取置信度最高的；未配置范围时所有框均为候选
    bool has_roi = (int)active_roi_poly_.size() >= 3;
    int best = -1;
    for (int i = 0; i < (int)dets.size(); i++) {
        const auto& d = dets[i];
        if (has_roi) {
            cv::Point center(d.bbox.x + d.bbox.width / 2,
                             d.bbox.y + d.bbox.height / 2);
            bool center_in_roi = cv::pointPolygonTest(active_roi_poly_, center, false) >= 0;
            if (verbose) {
                std::cout << "[DEBUG] valid_roi det[" << i << "] center=("
                          << center.x << "," << center.y << ") in_roi="
                          << (center_in_roi ? "true" : "false") << std::endl;
            }
            if (!center_in_roi) {
                continue;
            }
        }
        if (best < 0 || d.confidence > dets[best].confidence) {
            best = i;
        }
    }

    if (best < 0) {
        // 未检出目标，或检出框均不在当前工位有效检测范围内
        result.out_of_roi = has_roi && !dets.empty();
        auto t1 = std::chrono::high_resolution_clock::now();
        result.inference_time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        result.annotated_image = createAnnotatedImage(image, result);
        return result;
    }

    const Detection& sel = dets[best];
    cv::Rect roi = InferHelper::safeROI(
        sel.bbox.x, sel.bbox.y, sel.bbox.width, sel.bbox.height,
        image.cols, image.rows);
    if (roi.area() <= 0) {
        auto t1 = std::chrono::high_resolution_clock::now();
        result.inference_time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        result.annotated_image = createAnnotatedImage(image, result);
        return result;
    }

    result.detected = true;
    result.roi = roi;
    result.det_confidence = sel.confidence;

    // 置信度门槛：低于配置阈值时不送 OCR 模型，直接返回（结果图画框并标注 LOW CONF）
    if (sel.confidence < config_.det_conf_threshold) {
        result.low_confidence = true;
        if (verbose) {
            std::cout << "  det conf=" << sel.confidence
                      << " < threshold=" << config_.det_conf_threshold
                      << ", skip ocr" << std::endl;
        }
        auto t_skip = std::chrono::high_resolution_clock::now();
        result.inference_time_ms = std::chrono::duration<double, std::milli>(t_skip - t0).count();
        result.annotated_image = createAnnotatedImage(image, result);
        return result;
    }

    if (verbose) {
        std::cout << "  best det[" << best << "] roi=(" << roi.x << "," << roi.y
                  << "," << roi.width << "," << roi.height << ")" << std::endl;
    }

    // ---- OCR 识别模型：定位框裁剪送检 ----
    cv::Mat crop = image(roi).clone();
    if (crop.channels() == 1) {
        cv::Mat crop_bgr;
        cv::cvtColor(crop, crop_bgr, cv::COLOR_GRAY2BGR);
        crop = crop_bgr;
    }
    result.det_crop = crop.clone();

    std::vector<cv::Mat> ocr_imgs = {crop};
    std::vector<OCRResult> ocr_results;
    ocr_->process(ocr_imgs, ocr_results);

    auto t1 = std::chrono::high_resolution_clock::now();
    result.inference_time_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (!ocr_results.empty() && !ocr_results[0].boxes.empty()) {
        result.result = ocr_results[0].boxes[0].text;
        result.ocr_confidence = ocr_results[0].boxes[0].confidence;
    }

    if (verbose) {
        std::cout << "  ocr result=" << result.result
                  << " conf=" << result.ocr_confidence << std::endl;
    }

    result.annotated_image = createAnnotatedImage(image, result);
    return result;
}

cv::Mat FeigangcaoPipeline::createAnnotatedImage(
    const cv::Mat& src_img,
    const FeigangcaoPipelineResult& result)
{
    cv::Mat annotated = src_img.clone();

    // 有效检测范围多边形：蓝色线绘制
    if ((int)active_roi_poly_.size() >= 3) {
        cv::polylines(annotated, active_roi_poly_, true, cv::Scalar(255, 0, 0), 4);
    }

    // 无检测框中心点落在有效检测范围内而跳过 OCR：图上标注
    if (result.out_of_roi) {
        cv::putText(annotated, "OUT OF ROI", cv::Point(10, 60),
                    cv::FONT_HERSHEY_SIMPLEX, 2.0, cv::Scalar(255, 0, 0), 5);
    }

    // 定位框置信度低于阈值而跳过 OCR：图上标注（与 OUT OF ROI 互斥）
    if (result.low_confidence) {
        cv::putText(annotated, "LOW CONF", cv::Point(10, 60),
                    cv::FONT_HERSHEY_SIMPLEX, 2.0, cv::Scalar(0, 0, 255), 5);
    }

    // 定位框：绿色，左上角写定位置信度，右上角写 OCR 识别置信度（便于现场调阈值）
    if (result.detected) {
        cv::rectangle(annotated, result.roi, cv::Scalar(0, 255, 0), 4);

        std::string det_label = cv::format("det:%.2f", result.det_confidence);
        int baseline = 0;
        cv::Size det_size = cv::getTextSize(det_label, cv::FONT_HERSHEY_SIMPLEX, 1.2, 3, &baseline);
        cv::putText(annotated, det_label,
                    cv::Point(result.roi.x, result.roi.y - 8),
                    cv::FONT_HERSHEY_SIMPLEX, 1.2, cv::Scalar(0, 255, 0), 3);

        // OCR 置信度右对齐画在定位框右上角（未送 OCR 时不画）；
        // 框太窄放不下两个标签时，OCR 标签上移一行避免重叠
        if (!result.low_confidence) {
            std::string ocr_label = cv::format("ocr:%.2f", result.ocr_confidence);
            cv::Size ocr_size = cv::getTextSize(ocr_label, cv::FONT_HERSHEY_SIMPLEX, 1.2, 3, &baseline);
            int ocr_x = std::max(result.roi.x + result.roi.width - ocr_size.width, 0);
            int ocr_y = std::max(result.roi.y - 8, ocr_size.height);
            if (result.roi.width < det_size.width + ocr_size.width) {
                ocr_y -= det_size.height + 12;
            }
            cv::putText(annotated, ocr_label,
                        cv::Point(ocr_x, ocr_y),
                        cv::FONT_HERSHEY_SIMPLEX, 1.2, cv::Scalar(255, 0, 255), 3);
        }
    }

    // 最终 OCR 识别文本写在原图左上角，红色字
    if (!result.result.empty()) {
        cv::putText(annotated, result.result, cv::Point(10, 120),
                    cv::FONT_HERSHEY_SIMPLEX, 4.0, cv::Scalar(0, 0, 255), 8);
    }

    return annotated;
}

void FeigangcaoPipeline::warmup()
{
    std::cout << "[INFO] Warming up feigangcao models (10 iterations)..." << std::endl;
    std::vector<cv::Mat> dummy = {cv::Mat(640, 640, CV_8UC3, cv::Scalar(0, 0, 0))};

    for (int i = 0; i < 10; i++) {
        std::vector<DetectionResult> det_results;
        detector_->process(dummy, det_results);
    }
    std::cout << "[OK] Detector warmed up (10 iterations)" << std::endl;

    for (int i = 0; i < 10; i++) {
        std::vector<OCRResult> ocr_results;
        ocr_->process(dummy, ocr_results);
    }
    std::cout << "[OK] OCR model warmed up (10 iterations)" << std::endl;
}

} // namespace Pipeline
} // namespace JHDeepCore
