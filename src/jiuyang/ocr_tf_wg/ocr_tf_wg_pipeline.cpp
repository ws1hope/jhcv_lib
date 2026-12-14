#include "ocr_tf_wg_pipeline.h"
#include "jhdeepcore_inference/onnx_inference.h"
#include "wangang_detector.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <map>
#include <numeric>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace JHDeepCore {
namespace Pipeline {

// 各断面 OCR 文本用逗号连接（多断面时 result 形如 "xxx,yyy"）
static std::string joinSectionTexts(const std::vector<OcrTfWgSectionResult>& sections)
{
    std::string out;
    for (const auto& sec : sections) {
        if (sec.ocr_text.empty()) continue;
        if (!out.empty()) out += ",";
        out += sec.ocr_text;
    }
    return out;
}

// penma 编号纠错（config_.char_correction 开启时调用）：
//   绝对第 3 位固定 'T'；绝对第 11 位限定 A/W/X，识别为其他字符（如 K）改为 'X'
// offset：本段文本在整段结果中的起始绝对位置（0 基，按字符拆分时传入前序字符总长）；
// 文本长度不足的位跳过。
static std::string correctPenmaTextAt(const std::string& in, int offset)
{
    std::string out = in;
    // 绝对位 pos（1 基）对应 out 下标 pos - 1 - offset
    int idx3 = 3 - 1 - offset;
    if (idx3 >= 0 && idx3 < (int)out.size() && out[idx3] != 'T') {
        out[idx3] = 'T';
    }
    int idx11 = 11 - 1 - offset;
    if (idx11 >= 0 && idx11 < (int)out.size()) {
        char& c = out[idx11];
        if (c != 'A' && c != 'W' && c != 'X') c = 'X';
    }
    return out;
}

// 断面前缀投票纠错（config_.prefix_correction 开启时调用）：
// 业务前提：断面检测定位出多个结果时，各断面 OCR 文本的前 10 位一定相同
// （仅末尾断面编号不同）。对前 10 位逐位做多数投票：
//   某位上出现次数最多（>=2 票且无并列）的字符为基准，
//   与基准不一致的断面该位纠正为基准字符；
//   该位并列或有效票 <2 时不纠错；文本长度不足该位的断面不参与该位。
// 返回纠正的字符总数（用于日志）。直接修改各 sec.ocr_text。
static int correctSectionPrefixes(std::vector<OcrTfWgSectionResult>& sections)
{
    const int kPrefixLen = 10;

    std::vector<OcrTfWgSectionResult*> valid;
    for (auto& sec : sections) {
        if (!sec.ocr_text.empty()) valid.push_back(&sec);
    }
    if (valid.size() < 2) return 0;

    int corrected = 0;
    for (int pos = 0; pos < kPrefixLen; pos++) {
        std::map<char, int> votes;
        for (const auto* sec : valid) {
            if ((int)sec->ocr_text.size() > pos) votes[sec->ocr_text[pos]]++;
        }
        if (votes.size() < 2) continue;

        char best = 0;
        int best_count = 0;
        bool tie = false;
        for (const auto& kv : votes) {
            if (kv.second > best_count) {
                best = kv.first;
                best_count = kv.second;
                tie = false;
            } else if (kv.second == best_count) {
                tie = true;
            }
        }
        // 基准需获得多数（>=2 票且无并列）
        if (best_count < 2 || tie) continue;

        for (auto* sec : valid) {
            if ((int)sec->ocr_text.size() > pos && sec->ocr_text[pos] != best) {
                sec->ocr_text[pos] = best;
                corrected++;
            }
        }
    }
    return corrected;
}

// 按多边形/矩形 ROI 裁剪图像：取顶点外接矩形（clamp 到图像内）作为裁剪范围；
// 顶点 >=3 时按多边形掩膜把区域外像素置黑。bounds 返回实际裁剪矩形（原图坐标）
static cv::Mat cropRoiRegion(const JHDeepCore::OcrTfWgRoi& roi,
                             const cv::Mat& image, cv::Rect& bounds)
{
    bounds = cv::Rect();
    if (roi.points.size() < 2 || image.empty()) return cv::Mat();

    int x_min = roi.points[0][0], y_min = roi.points[0][1];
    int x_max = x_min, y_max = y_min;
    for (const auto& p : roi.points) {
        x_min = std::min(x_min, p[0]);
        y_min = std::min(y_min, p[1]);
        x_max = std::max(x_max, p[0]);
        y_max = std::max(y_max, p[1]);
    }
    bounds = ImageHelper::safeClampROI(x_min, y_min, x_max - x_min, y_max - y_min,
                                       image.cols, image.rows);
    if (bounds.area() <= 0) return cv::Mat();

    cv::Mat region = image(bounds).clone();
    if (roi.points.size() > 2) {
        // 多边形 ROI：区域外像素置黑（多边形顶点平移到裁剪图坐标）
        std::vector<cv::Point> poly;
        poly.reserve(roi.points.size());
        for (const auto& p : roi.points) {
            poly.push_back(cv::Point(p[0] - bounds.x, p[1] - bounds.y));
        }
        cv::Mat mask = cv::Mat::zeros(region.size(), CV_8UC1);
        cv::fillPoly(mask, std::vector<std::vector<cv::Point>>{poly}, cv::Scalar(255));
        cv::Mat masked = cv::Mat::zeros(region.size(), region.type());
        region.copyTo(masked, mask);
        region = masked;
    }
    return region;
}

// 两点矩形展开为 4 角；>=3 点直接作为多边形顶点
static OcrTfWgRoiDraw makeRoiDraw(const JHDeepCore::OcrTfWgRoi& roi, const cv::Rect& bounds)
{
    OcrTfWgRoiDraw draw;
    draw.bounds = bounds;
    if (roi.points.size() == 2) {
        int x1 = roi.points[0][0], y1 = roi.points[0][1];
        int x2 = roi.points[1][0], y2 = roi.points[1][1];
        draw.points = {cv::Point(x1, y1), cv::Point(x2, y1),
                       cv::Point(x2, y2), cv::Point(x1, y2)};
    } else {
        for (const auto& p : roi.points) {
            draw.points.push_back(cv::Point(p[0], p[1]));
        }
    }
    return draw;
}

// 在结果图上绘制检测区域：黄色闭合折线（矩形即矩形框）+ 外接矩形左上角 roiN 标注
// （标注越出图顶时改画到框内）
static void drawRoiRegions(cv::Mat& img, const std::vector<OcrTfWgRoiDraw>& rois)
{
    const cv::Scalar roi_color(0, 255, 255);
    for (int i = 0; i < (int)rois.size(); i++) {
        if (rois[i].points.size() < 2) continue;
        std::vector<std::vector<cv::Point>> pts{rois[i].points};
        cv::polylines(img, pts, true, roi_color, 2, cv::LINE_AA);
        cv::Point label_pos(rois[i].bounds.x + 4, rois[i].bounds.y - 6);
        if (label_pos.y < 15) label_pos.y = rois[i].bounds.y + 18;
        cv::putText(img, cv::format("roi%d", i + 1), label_pos,
                    cv::FONT_HERSHEY_SIMPLEX, 0.6, roi_color, 2);
    }
}

OcrTfWgPipeline::OcrTfWgPipeline(const OcrTfWgServerConfig& config)
    : config_(config)
{
    int dev_id = (config_.device == "cuda" || config_.device == "gpu") ? 0 : -1;

    // iou=0.9：与 tiangangfujian 的 char_seg_ 一致，宽松保留全部字符候选框，
    // 避免密集字符在 NMS 阶段被误去重。
    char_seg_ = std::make_unique<InstanceSegmenter>(config_.char_seg_model, "", dev_id, "",
                                                     0.25f, 0.9f);
    std::cout << "[OK] OcrTfWg char seg model loaded: " << config_.char_seg_model << std::endl;

    // 字符方向分类模型（class_id 0=正向,1=翻转180°）；未配置则回退几何规则判向
    if (!config_.direction_cls_model.empty()) {
        direction_cls_ = std::make_unique<Classifier>(config_.direction_cls_model, "", dev_id);
        std::cout << "[OK] OcrTfWg direction cls model loaded: "
                  << config_.direction_cls_model << std::endl;
    } else {
        std::cout << "[INFO] OcrTfWg direction cls model not configured, "
                     "fallback to geometry rule" << std::endl;
    }

    ocr_ = std::make_unique<OCRRecognizer>(config_.ocr_model, config_.ocr_label, dev_id);
    std::cout << "[OK] OcrTfWg OCR model loaded: " << config_.ocr_model << std::endl;

    // 脱方检测模型（语义分割 + 四角直角判定 + 对角线差判定，同 section_angle）；
    // 未配置则服务层脱方节点返回 NA 占位
    if (!config_.tuofang_model.empty()) {
        tuofang_ = std::make_unique<SectionAngleChecker>(
            config_.tuofang_model, config_.tuofang_target_class_id,
            config_.tuofang_angle_tolerance_deg, config_.tuofang_label, dev_id);
        std::cout << "[OK] OcrTfWg tuofang seg model loaded: "
                  << config_.tuofang_model << std::endl;
    } else {
        std::cout << "[INFO] OcrTfWg tuofang model not configured, "
                     "tuofang returns NA" << std::endl;
    }

    if (!config_.wangang_model.empty()) {
        auto model = std::make_unique<inference::OnnxInference>(
            config_.wangang_model, dev_id >= 0 ? "cuda" : "cpu");
        if (model->LoadModel()) wangang_ = std::move(model);
    }

    warmup();
}

OcrTfWgPipeline::~OcrTfWgPipeline() = default;

void OcrTfWgPipeline::warmup()
{
    std::cout << "[INFO] Warming up ocr_tf_wg models..." << std::endl;
    std::vector<cv::Mat> dummy = {cv::Mat(640, 640, CV_8UC3, cv::Scalar(0, 0, 0))};

    std::vector<InstanceSegmentationResult> seg_results;
    char_seg_->process(dummy, seg_results);
    std::cout << "[OK] Char seg warmed up" << std::endl;

    if (direction_cls_) {
        std::vector<cv::Mat> cls_dummy = {cv::Mat(224, 224, CV_8UC3, cv::Scalar(0, 0, 0))};
        std::vector<ClassificationResult> cls_results;
        direction_cls_->process(cls_dummy, cls_results);
        std::cout << "[OK] Direction classifier warmed up" << std::endl;
    }

    std::vector<OCRResult> ocr_results;
    ocr_->process(dummy, ocr_results);
    std::cout << "[OK] OCR recognizer warmed up" << std::endl;

    if (tuofang_) {
        std::vector<SectionAngleItem> tuofang_results;
        tuofang_->process(dummy[0], tuofang_results);
        std::cout << "[OK] Tuofang checker warmed up" << std::endl;
    }

    std::cout << "[OK] Warmup complete." << std::endl;
}

OcrTfWgPipelineResult OcrTfWgPipeline::process(const std::string& station_id,
                                               const cv::Mat& image, bool verbose)
{
    OcrTfWgPipelineResult result;
    std::vector<OcrTfWgSectionResult> sections;

    // 按工位取该工位 penma（喷号）任务的 ROI 列表；
    // 工位不存在或未配置 ROI 时整图处理
    const std::vector<JHDeepCore::OcrTfWgRoi>* rois = nullptr;
    for (const auto& sr : config_.station_rois) {
        if (sr.station_id == station_id) {
            rois = &sr.penma.rois;
            break;
        }
    }

    // 检测区域（ROI，clamp 后实际推理范围），画到结果图上；整图处理时为空
    std::vector<OcrTfWgRoiDraw> used_rois;
    if (rois == nullptr || rois->empty()) {
        // 未配置 ROI：整图作为一个断面处理
        if (verbose) std::cout << "[DEBUG] No rois configured for station "
                               << station_id << ", process whole image" << std::endl;
        processRegion(image, cv::Point(0, 0), 0, verbose, sections);
    } else {
        // 全局固定 ROI 列表：逐区域裁剪后独立处理
        if (verbose) std::cout << "[DEBUG] " << rois->size()
                               << " roi(s) configured for station " << station_id << std::endl;
        for (int i = 0; i < (int)rois->size(); i++) {
            cv::Rect bounds;
            cv::Mat region = cropRoiRegion((*rois)[i], image, bounds);
            if (region.empty()) {
                if (verbose) std::cout << "[DEBUG] roi" << (i + 1)
                                       << " invalid, skip" << std::endl;
                continue;
            }
            if (verbose) {
                std::cout << "[DEBUG] roi" << (i + 1) << " = (" << bounds.x << ","
                          << bounds.y << "," << bounds.width << "," << bounds.height
                          << ")" << std::endl;
            }
            used_rois.push_back(makeRoiDraw((*rois)[i], bounds));
            processRegion(region, bounds.tl(), i + 1, verbose, sections);
        }
    }

    // 断面按原图 x 从左到右排序，拼接结果符合阅读顺序
    std::sort(sections.begin(), sections.end(),
        [](const OcrTfWgSectionResult& a, const OcrTfWgSectionResult& b) {
            return a.bbox_on_src.x < b.bbox_on_src.x;
        });

    // 单字符识别结果视为误检（污渍/杂点被检出为孤立单字符断面）：
    // 不参与前缀投票、不拼入 result、不画在结果图上。
    // 剔除后再做前缀投票，避免误检结果污染多数投票。
    std::vector<OcrTfWgSectionResult> valid_sections;
    for (auto& sec : sections) {
        if (sec.ocr_text.size() == 1) {
            if (verbose) {
                std::cout << "[INFO] drop single-char section: \"" << sec.ocr_text
                          << "\"" << std::endl;
            }
            continue;
        }
        valid_sections.push_back(std::move(sec));
    }
    sections = std::move(valid_sections);

    // 多断面前 10 位多数投票纠错（业务前提：前 10 位一定相同）
    if (config_.prefix_correction) {
        int fixed = correctSectionPrefixes(sections);
        if (verbose && fixed > 0) {
            std::cout << "[INFO] prefix vote: " << fixed
                      << " char(s) corrected in section prefixes" << std::endl;
        }
    }

    result.sections = sections;
    result.all_results = joinSectionTexts(sections);
    result.annotated_image = createAnnotatedImage(image, result.sections, used_rois);

    return result;
}

bool OcrTfWgPipeline::tuofangEnabled() const
{
    return tuofang_ != nullptr;
}

OcrTfWgTuofangResult OcrTfWgPipeline::processTuofang(const std::string& station_id,
                                                     const cv::Mat& image, bool verbose)
{
    OcrTfWgTuofangResult result;
    if (!tuofang_ || image.empty()) return result;

    // 实际参与推理的 ROI（多边形/矩形，原图坐标），用于画到结果图上；整图推理时为空
    std::vector<OcrTfWgRoiDraw> used_rois;

    // 单个实例结果换算到原图坐标并统一编号（多 ROI 时各区域独立计数 1..N，
    // 这里按收集顺序全图重新编号，保证结果图与 items 的 id 唯一）
    auto collect = [&](const std::vector<SectionAngleItem>& items, const cv::Point& offset) {
        for (const auto& it : items) {
            OcrTfWgTuofangItem out;
            out.instance_id = static_cast<int>(result.items.size()) + 1;
            for (int k = 0; k < 4; k++) {
                out.corners[k] = it.corners[k] + cv::Point2f(
                    static_cast<float>(offset.x), static_cast<float>(offset.y));
                out.angles[k] = it.angles[k];
            }
            out.has_alert = it.has_alert;
            // 对角线长度与差占比（角点顺时针排序：d0=角0-角2，d1=角1-角3）
            out.diagonal0 = cv::norm(out.corners[2] - out.corners[0]);
            out.diagonal1 = cv::norm(out.corners[3] - out.corners[1]);
            float dmax = std::max(out.diagonal0, out.diagonal1);
            out.diagonal_diff_ratio =
                dmax > 1e-3f ? std::abs(out.diagonal0 - out.diagonal1) / dmax : 0.f;
            // 对角线差判定（tuofang_diagonal_diff_tolerance<=0 不启用）
            bool diag_alert = config_.tuofang_diagonal_diff_tolerance > 0.f &&
                out.diagonal_diff_ratio > config_.tuofang_diagonal_diff_tolerance;
            out.has_alert = out.has_alert || diag_alert;
            if (verbose) {
                std::cout << "  tuofang inst#" << out.instance_id
                          << " angles=" << out.angles[0] << "," << out.angles[1]
                          << "," << out.angles[2] << "," << out.angles[3]
                          << " diag d0=" << out.diagonal0 << " d1=" << out.diagonal1
                          << " diff=" << out.diagonal_diff_ratio * 100.f << "%"
                          << (out.has_alert ? " ALERT" : " OK")
                          << (diag_alert ? " [diagonal]" : "") << std::endl;
            }
            result.items.push_back(out);
        }
    };

    // 按工位取该工位脱方任务的 ROI 列表；工位不存在或未配置 ROI 时整图推理
    const std::vector<JHDeepCore::OcrTfWgRoi>* rois = nullptr;
    for (const auto& sr : config_.station_rois) {
        if (sr.station_id == station_id) {
            rois = &sr.tuofang.rois;
            break;
        }
    }

    if (rois == nullptr || rois->empty()) {
        if (verbose) std::cout << "[DEBUG] No tuofang rois configured for station "
                               << station_id << ", process whole image" << std::endl;
        std::vector<SectionAngleItem> items;
        tuofang_->process(image, items);
        collect(items, cv::Point(0, 0));
        result.section_crops.push_back(image.clone());
    } else {
        if (verbose) std::cout << "[DEBUG] " << rois->size()
                               << " tuofang roi(s) configured for station "
                               << station_id << std::endl;
        for (int i = 0; i < (int)rois->size(); i++) {
            cv::Rect bounds;
            cv::Mat region = cropRoiRegion((*rois)[i], image, bounds);
            if (region.empty()) {
                if (verbose) std::cout << "[DEBUG] tuofang roi" << (i + 1)
                                       << " invalid, skip" << std::endl;
                continue;
            }
            if (verbose) {
                std::cout << "[DEBUG] tuofang roi" << (i + 1) << " = ("
                          << bounds.x << "," << bounds.y << ","
                          << bounds.width << "," << bounds.height << ")" << std::endl;
            }
            std::vector<SectionAngleItem> items;
            tuofang_->process(region, items);
            // ROI 内角点偏移回原图坐标
            collect(items, bounds.tl());
            used_rois.push_back(makeRoiDraw((*rois)[i], bounds));
            result.section_crops.push_back(region);
        }
    }

    result.annotated_image = createTuofangAnnotatedImage(
        image, result.items, used_rois, config_.tuofang_diagonal_diff_tolerance);
    return result;
}

OcrTfWgWangangResult OcrTfWgPipeline::processWangang(const std::string& station_id,
                                                     const cv::Mat& image, bool verbose)
{
    OcrTfWgWangangResult result;
    const bool configured = !config_.wangang_model.empty();
    if (configured) result.state_flag = "NG";
    if (image.empty()) return result;

    // ① 按工位旋转弯钢相机图：east 左转 90°（逆时针）、west 右转 90°（顺时针），
    //    其余工位不旋转。旋转后图像宽高互换
    if (station_id == "east_detect") {
        cv::rotate(image, result.rotated_image, cv::ROTATE_90_COUNTERCLOCKWISE);
    } else if (station_id == "west_detect") {
        cv::rotate(image, result.rotated_image, cv::ROTATE_90_CLOCKWISE);
    } else {
        result.rotated_image = image;
    }
    const cv::Mat& work = result.rotated_image;
    if (verbose) {
        std::cout << "[DEBUG] wangang rotated: " << work.cols << "x" << work.rows
                  << " (station " << station_id << ")" << std::endl;
    }

    // ② 按工位取该工位弯钢任务的 ROI（按旋转后图像坐标配置）；
    //    工位不存在或未配置 ROI 时保留旋转后整图
    const std::vector<JHDeepCore::OcrTfWgRoi>* rois = nullptr;
    for (const auto& sr : config_.station_rois) {
        if (sr.station_id == station_id) {
            rois = &sr.wangang.rois;
            break;
        }
    }

    if (rois == nullptr || rois->empty()) {
        if (verbose) std::cout << "[DEBUG] No wangang rois configured for station "
                               << station_id << ", keep whole rotated image" << std::endl;
        result.section_crops.push_back(work.clone());
    } else {
        if (verbose) std::cout << "[DEBUG] " << rois->size()
                               << " wangang roi(s) configured for station "
                               << station_id << std::endl;
        for (int i = 0; i < (int)rois->size(); i++) {
            cv::Rect bounds;
            cv::Mat region = cropRoiRegion((*rois)[i], work, bounds);
            if (region.empty()) {
                if (verbose) std::cout << "[DEBUG] wangang roi" << (i + 1)
                                       << " invalid, skip" << std::endl;
                continue;
            }
            if (verbose) {
                std::cout << "[DEBUG] wangang roi" << (i + 1) << " = ("
                          << bounds.x << "," << bounds.y << ","
                          << bounds.width << "," << bounds.height << ")" << std::endl;
            }
            result.rois.push_back(makeRoiDraw((*rois)[i], bounds));
            result.section_crops.push_back(region);
        }
    }

    result.annotated_image = work.clone();
    drawRoiRegions(result.annotated_image, result.rois);
    if (!configured) return result;

    bool has_alert = false;
    bool failed = result.section_crops.empty() ||
        (rois && !rois->empty() && result.section_crops.size() != rois->size());
    for (size_t i = 0; i < result.section_crops.size(); ++i) {
        const cv::Mat& crop = result.section_crops[i];
        const cv::Rect bounds = result.rois.empty() ? cv::Rect(cv::Point(), crop.size())
                                                    : result.rois[i].bounds;
        WangangDetection detection;
        if (!wangang_) {
            detection.reason = "Model unavailable";
        } else {
            try {
                const cv::Mat mask = wangang_->InferBinarySegmentationMask(crop);
                detection = detectWangang(mask);
            } catch (const std::exception& error) {
                detection.reason = "Inference failed";
                std::cerr << "[WARN] wangang ROI " << i + 1 << ": " << error.what() << '\n';
            }
        }
        drawWangangDetection(result.annotated_image, bounds, detection);
        has_alert = has_alert || detection.bent;
        failed = failed || !detection.valid;
        if (verbose) {
            const auto hits = [](const std::vector<WangangWindow>& windows) {
                return std::count_if(windows.begin(), windows.end(), [](const WangangWindow& window) {
                    return window.direction != 0;
                });
            };
            std::cout << "[DEBUG] wangang ROI " << i + 1 << ": " << detection.reason
                      << ", body " << hits(detection.body_windows) << '/' << detection.body_windows.size()
                      << ", tip " << hits(detection.tip_windows) << '/' << detection.tip_windows.size() << '\n';
        }
    }
    result.state_flag = has_alert ? "YES" : failed ? "NG" : "NO";
    return result;
}

void OcrTfWgPipeline::processRegion(const cv::Mat& region_img,
                                    const cv::Point& region_offset,
                                    int roi_index,
                                    bool verbose,
                                    std::vector<OcrTfWgSectionResult>& sections)
{
    // 无断面检测模型：整个区域（ROI 裁剪图或整图）即一个断面，直接进字符实例分割
    if (region_img.empty()) return;

    OcrTfWgSectionResult sec;
    sec.roi_index = roi_index;
    sec.bbox_on_src = cv::Rect(region_offset, region_img.size());

    cv::Mat section_img = region_img.clone();
    sec.section_image = section_img;

    if (verbose) {
        std::cout << "[DEBUG] region roi" << roi_index << " = ("
                  << sec.bbox_on_src.x << "," << sec.bbox_on_src.y << ","
                  << sec.bbox_on_src.width << "," << sec.bbox_on_src.height << ")"
                  << std::endl;
    }

    // 字符实例分割 + 断面角度矫正
    cv::Mat rotated_image;
    std::vector<CharCropInfo> char_crops;
    detectAndRotateChars(section_img, rotated_image, char_crops);
    sec.rotated_image = rotated_image;

    if (char_crops.empty()) {
        if (verbose) std::cout << "  roi" << roi_index << " no chars detected" << std::endl;
        sections.push_back(std::move(sec));
        return;
    }

    if (verbose) std::cout << "  roi" << roi_index << " "
                           << char_crops.size() << " chars detected" << std::endl;

    // 方向先验：方向分类模型（取面积最大的字符片段单次分类）或几何规则；
    // 后续若启用双向识别，再由 OCR 投票覆盖该结论
    int dir_flag = direction_cls_ ? classifyDirectionByModel(char_crops)
                                  : classifyDirectionByGeometry(char_crops);
    const int dir_hint = dir_flag;
    if (verbose) std::cout << "  roi" << roi_index << " direction: " << dir_flag
                           << (dir_flag == 180 ? " (flip 180)" : "")
                           << (direction_cls_ ? " [model]" : " [geometry]")
                           << std::endl;

    // ---- 逐块识别（与阅读顺序无关：先拿结果，再定方向，最后排序） ----
    // 0° 方向 = 角度矫正后的字符图；180° 方向 = 其 180° 翻转（cv::flip -1）。
    // ocr_flip_retry_conf_threshold>0 时两个方向都识别，供方向投票使用；
    // =0 时只识别方向先验对应的那一版，行为与旧版本一致。
    struct BlockOcr {
        std::string text[2];           // [0]=0°方向, [1]=180°方向
        float conf[2] = {-1.f, -1.f};  // -1=该方向未识别
    };
    const bool dual_ocr = config_.ocr_flip_retry_conf_threshold > 0.f;
    std::vector<BlockOcr> blocks(char_crops.size());

    auto ocrInto = [&](const cv::Mat& img, std::string& text, float& conf) {
        cv::Mat bgr;
        if (img.channels() == 1) cv::cvtColor(img, bgr, cv::COLOR_GRAY2BGR);
        else bgr = img;
        std::vector<cv::Mat> imgs = {bgr};
        std::vector<OCRResult> results;
        ocr_->process(imgs, results);
        text.clear();
        conf = 0.f;
        if (!results.empty() && !results[0].boxes.empty()) {
            text = results[0].boxes[0].text;
            conf = results[0].boxes[0].confidence;
        }
    };

    for (int i = 0; i < (int)char_crops.size(); i++) {
        BlockOcr& b = blocks[i];
        if (dual_ocr) {
            ocrInto(char_crops[i].image, b.text[0], b.conf[0]);
            cv::Mat flipped;
            cv::flip(char_crops[i].image, flipped, -1);
            ocrInto(flipped, b.text[1], b.conf[1]);
        } else if (dir_hint == 180) {
            cv::Mat flipped;
            cv::flip(char_crops[i].image, flipped, -1);
            ocrInto(flipped, b.text[1], b.conf[1]);
        } else {
            ocrInto(char_crops[i].image, b.text[0], b.conf[0]);
        }
    }

    // ---- 整体方向判定：按各块的 OCR 置信度比较（无阈值参数） ----
    // 每块：180° 方向识别置信度更高记 1 票 180°，0° 方向更高记 1 票 0°；
    // 票数多者为本断面的最终方向，平票或无有效块时沿用方向先验。
    // 逐块识别与排列顺序解耦：先定整体方向，再按该方向排列文本段（见下）。
    int vote_180 = 0, vote_0 = 0, vote_total = 0;
    if (dual_ocr) {
        for (const auto& b : blocks) {
            if (b.text[0].empty() && b.text[1].empty()) continue;  // 无有效结果不计票
            vote_total++;
            if (b.conf[1] > b.conf[0]) vote_180++;
            else if (b.conf[0] > b.conf[1]) vote_0++;
        }
        if (vote_180 > vote_0) dir_flag = 180;
        else if (vote_0 > vote_180) dir_flag = 0;
    }

    sec.direction_flag = dir_flag;
    sec.dir_fixed = (dir_flag != dir_hint);
    sec.vote_180 = vote_180;
    sec.vote_0 = vote_0;
    sec.vote_total = vote_total;
    if (verbose && dual_ocr) {
        std::cout << "  roi" << roi_index << " direction vote: 180=" << vote_180
                  << " 0=" << vote_0 << " total=" << vote_total
                  << " -> dir " << dir_flag
                  << (sec.dir_fixed ? " (fixed)" : "") << std::endl;
    }

    // ---- 按最终方向确定阅读顺序 ----
    // 阅读顺序按"角度矫正后"的字符中心 y（center_y）确定：
    // 矫正后文字沿竖直方向排列，y 顺序与阅读顺序一致，且不受文字块整体倾斜影响；
    //   dir_flag == 0   -> 升序（从上到下）
    //   dir_flag == 180 -> 降序（断面上下颠倒，阅读顺序反向）
    std::vector<int> order(char_crops.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
        [&](int a, int b) {
            return dir_flag == 180
                ? char_crops[a].center_y > char_crops[b].center_y
                : char_crops[a].center_y < char_crops[b].center_y;
        });

    // ---- 按阅读顺序组装结果：文本统一取最终方向那一版 ----
    std::string text;
    int text_offset = 0;
    for (int oi = 0; oi < (int)order.size(); oi++) {
        const int i = order[oi];
        const CharCropInfo& cc = char_crops[i];
        const BlockOcr& b = blocks[i];
        const int d = (dir_flag == 180) ? 1 : 0;   // 最终方向对应的识别结果

        OcrTfWgCharResult chr;
        chr.bbox_on_rotated = cc.bbox;
        chr.image_before_flip = cc.image.clone();
        if (dir_flag == 180) {
            cv::flip(cc.image, chr.image_after_flip, -1);
        } else {
            chr.image_after_flip = cc.image.clone();
        }
        chr.direction_flag = dir_flag;
        chr.center_y = cc.center_y;
        chr.orig_center_y = cc.orig_center_y;

        chr.ocr_text = config_.char_correction
                           ? correctPenmaTextAt(b.text[d], text_offset)
                           : b.text[d];
        chr.ocr_confidence = b.conf[d];
        // 反方向也识别过时记录其置信度；反向更高说明该块与断面方向不一致（排查用）
        const int other = 1 - d;
        if (b.conf[other] >= 0.f) {
            chr.flip_retried = true;
            chr.retry_confidence = b.conf[other];
            chr.retry_won = b.conf[other] > b.conf[d];
        }

        if (verbose) {
            std::cout << "    char[" << oi << "] text=\"" << b.text[d] << "\" conf="
                      << b.conf[d];
            if (chr.flip_retried) {
                std::cout << "/" << chr.retry_confidence
                          << (chr.retry_won ? " *" : "");
            }
            std::cout << " y=" << chr.center_y
                      << " orig_y=" << chr.orig_center_y
                      << (config_.char_correction
                              ? " -> \"" + chr.ocr_text + "\"" : "")
                      << std::endl;
        }
        sec.chars.push_back(std::move(chr));

        text += b.text[d];
        text_offset += (int)b.text[d].size();
    }

    sec.ocr_text = config_.char_correction
                       ? correctPenmaTextAt(text, 0) : text;
    sections.push_back(std::move(sec));
}

void OcrTfWgPipeline::detectAndRotateChars(const cv::Mat& section_roi,
                                           cv::Mat& rotated_image,
                                           std::vector<CharCropInfo>& char_crops)
{
    char_crops.clear();

    std::vector<cv::Mat> imgs = {section_roi};
    std::vector<InstanceSegmentationResult> results;
    char_seg_->process(imgs, results);

    if (results.empty() || results[0].num_detections <= 0) return;

    auto& det = results[0];
    std::vector<CharAngleInfo> char_infos;

    // 字符重复定位去重（config_.char_dedup 开关，默认开）：
    // char_seg 的 NMS 阈值放宽到 0.9 以保留密集字符，副作用是同一字符区域
    // 可能输出两个高度重叠的框（IoU 通常 0.6~0.9，NMS 0.9 拦不住）。
    // 按 IoU > 0.6 判为重复（相邻不同字符组并排排列，IoU 远低于此），
    // 保留置信度高的框。必须在旋转/判向/OCR 之前做：
    //   1) 重复框会污染旋转角度投票与中心点计算
    //   2) 判向按断面内字符投票，多出的重复框会导致误判
    //   3) OCR 拼接会出现重复文本，且纠错位（第 3/11 位）偏移会算错
    std::vector<int> keep_idx;
    if (config_.char_dedup && det.num_detections > 1) {
        std::vector<char> removed(det.num_detections, 0);
        for (int i = 0; i < det.num_detections; i++) {
            if (removed[i]) continue;
            for (int j = i + 1; j < det.num_detections; j++) {
                if (removed[j]) continue;
                const cv::Rect& a = det.detections[i].bbox;
                const cv::Rect& b = det.detections[j].bbox;
                int inter_area = (a & b).area();
                if (inter_area <= 0) continue;
                int union_area = a.area() + b.area() - inter_area;
                if (union_area <= 0) continue;
                float iou = (float)inter_area / union_area;
                if (iou <= 0.6f) continue;
                // 保留置信度高的框，另一个剔除
                if (det.detections[j].confidence > det.detections[i].confidence) {
                    removed[i] = 1;
                    break;
                }
                removed[j] = 1;
            }
        }
        for (int i = 0; i < det.num_detections; i++) {
            if (!removed[i]) keep_idx.push_back(i);
        }
        int removed_count = det.num_detections - (int)keep_idx.size();
        if (removed_count > 0) {
            std::cout << "[INFO] char dedup: " << removed_count
                      << " duplicate box(es) removed" << std::endl;
        }
    } else {
        for (int i = 0; i < det.num_detections; i++) keep_idx.push_back(i);
    }

    for (int idx : keep_idx) {
        auto& d = det.detections[idx];
        auto& mask_full = det.masks[idx];

        cv::Rect safe = ImageHelper::safeClampROI(
            d.bbox.x, d.bbox.y, d.bbox.width, d.bbox.height,
            section_roi.cols, section_roi.rows);
        if (safe.area() <= 0) continue;

        cv::Mat mask_crop = mask_full(safe);
        MinAreaRectResult mr = ImageHelper::computeMinAreaRect(mask_crop);

        CharAngleInfo info;
        info.angle = mr.angle;
        info.center_x = mr.center_x;
        info.center_y = mr.center_y;
        info.class_id = d.class_id;
        info.bbox_offset = cv::Point2i(d.bbox.x, d.bbox.y);
        info.height = mr.height;
        for (int j = 0; j < 4; j++) info.corners[j] = mr.corners[j];
        char_infos.push_back(info);
    }

    if (char_infos.empty()) return;

    // 取高度最大字符的角度作为整断面矫正角度
    ImageHelper::sortByHeight(char_infos);
    float angle = char_infos.back().angle;

    int sum_x = 0, sum_y = 0;
    for (auto& info : char_infos) {
        sum_x += info.center_x + info.bbox_offset.x;
        sum_y += info.center_y + info.bbox_offset.y;
    }
    int center_x = sum_x / static_cast<int>(char_infos.size());
    int center_y = sum_y / static_cast<int>(char_infos.size());

    // bias 边距：旋转后角点可能越出原断面范围，四周补 30 像素黑边
    const int bias = 30;
    cv::Mat padded = cv::Mat::zeros(
        section_roi.rows + 2 * bias, section_roi.cols + 2 * bias, CV_8UC3);
    section_roi.copyTo(padded(cv::Rect(bias, bias, section_roi.cols, section_roi.rows)));

    int x_off = 0, y_off = 0;
    rotated_image = ImageHelper::rotateImageAroundPoint(
        padded, center_x + bias, center_y + bias, angle, x_off, y_off);

    char_crops = ImageHelper::rotateAndRemapBBoxes(
        char_infos, cv::Point2f(static_cast<float>(center_x),
                                 static_cast<float>(center_y)),
        angle, rotated_image, bias, bias, x_off, y_off);
}

// 方向判别（direction_cls_model 已配置时）：
// 取面积最大的字符片段（最完整、最可靠）单独送方向分类模型一次，
// 其分类结果（class_id 0=正向,1=翻转180°）作为整个断面的方向结果，
// 不再逐字符分类投票。
// dir_flip_conf_threshold > 0 时，翻转判定置信度低于阈值按 0 度处理。
int OcrTfWgPipeline::classifyDirectionByModel(const std::vector<CharCropInfo>& char_crops)
{
    // 选面积最大的字符片段（bbox 面积；旋转不改变面积）
    const CharCropInfo* best = nullptr;
    for (const auto& crop : char_crops) {
        if (crop.image.empty()) continue;
        if (best == nullptr || crop.bbox.area() > best->bbox.area()) {
            best = &crop;
        }
    }
    if (best == nullptr) return 0;

    cv::Mat bgr;
    if (best->image.channels() == 1)
        cv::cvtColor(best->image, bgr, cv::COLOR_GRAY2BGR);
    else
        bgr = best->image;

    std::vector<cv::Mat> cls_imgs = {bgr};
    std::vector<ClassificationResult> cls_results;
    direction_cls_->process(cls_imgs, cls_results);
    if (cls_results.empty() || cls_results[0].class_id != 1) return 0;

    float conf = cls_results[0].confidence;
    if (config_.dir_flip_conf_threshold > 0.f &&
        conf < config_.dir_flip_conf_threshold) {
        return 0;
    }
    return 180;
}

// 几何规则判向（direction_cls_model 未配置时的回退，同 tiangangfujian）：
// 三个字符按定位框 bbox.y 从小到大排列，取各自定位框最长边 max(width, height)：
//   中间字符最长边为三者最大，且 上 > 下 -> 序列「第二长 最长 最短」-> 0 度
//   中间字符最长边为三者最大，且 上 < 下 -> 序列「最短 最长 第二长」-> 180 度
// 其余情况（非 3 个字符 / 中间不是最长 / 上下相等）默认 0 度。
// 在副本上排序，不改变调用方 char_crops 的顺序（OCR 拼接仍按原顺序）。
int OcrTfWgPipeline::classifyDirectionByGeometry(
    const std::vector<CharCropInfo>& char_crops)
{
    if (char_crops.size() != 3) return 0;

    std::vector<CharCropInfo> sorted = char_crops;
    std::stable_sort(sorted.begin(), sorted.end(),
        [](const CharCropInfo& a, const CharCropInfo& b) {
            return a.bbox.y < b.bbox.y;
        });

    int len_top = std::max(sorted[0].bbox.width, sorted[0].bbox.height);
    int len_mid = std::max(sorted[1].bbox.width, sorted[1].bbox.height);
    int len_bot = std::max(sorted[2].bbox.width, sorted[2].bbox.height);

    // 中间字符必须是最长边最大者，否则规则不适用
    if (len_mid <= len_top || len_mid <= len_bot) return 0;

    if (len_top > len_bot) return 0;     // 第二长 最长 最短
    if (len_top < len_bot) return 180;   // 最短 最长 第二长
    return 0;                            // 上下相等无法判断，默认 0 度
}

// 脱方检测结果图绘制：每个实例画四边形边线 + 角点圆点 + 各角角度文本 + 中心实例号/状态，
// 告警实例红色、正常实例绿色（画法同 seg_angle_test drawItems）。
// 角度文本沿角点指向中心的反方向（外侧）偏移，避免压在边线上。
// rois 非空时把各检测区域画成黄色矩形并在左上角标注 roiN（配置了 ROI 才画）。
cv::Mat OcrTfWgPipeline::createTuofangAnnotatedImage(
    const cv::Mat& src_img,
    const std::vector<OcrTfWgTuofangItem>& items,
    const std::vector<OcrTfWgRoiDraw>& rois,
    float diag_tol)
{
    cv::Mat annotated = src_img.clone();
    if (annotated.empty()) return annotated;

    // 检测区域（ROI 多边形/矩形）：黄色闭合折线 + 左上角 roiN 标注
    drawRoiRegions(annotated, rois);

    for (const auto& item : items) {
        const cv::Scalar color = item.has_alert
            ? cv::Scalar(0, 0, 255) : cv::Scalar(0, 255, 0);

        cv::Point2f center(0.f, 0.f);
        for (int i = 0; i < 4; i++) center += item.corners[i];
        center *= 0.25f;

        for (int i = 0; i < 4; i++) {
            cv::line(annotated, item.corners[i], item.corners[(i + 1) % 4],
                     color, 2, cv::LINE_AA);
            cv::circle(annotated, item.corners[i], 5, color, -1, cv::LINE_AA);

            std::string angle_text = cv::format("%.1f deg", item.angles[i]);
            cv::Point2f dir = center - item.corners[i];
            float norm = cv::norm(dir);
            if (norm > 1.f) dir /= norm;
            else dir = cv::Point2f(1.f, 1.f);
            cv::Point origin(static_cast<int>(item.corners[i].x - dir.x * 22.f),
                             static_cast<int>(item.corners[i].y - dir.y * 22.f + 5.f));
            cv::putText(annotated, angle_text, origin,
                        cv::FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv::LINE_AA);
        }

        // 对角线（细线）：d0=角0-角2，d1=角1-角3
        cv::line(annotated, item.corners[0], item.corners[2], color, 1, cv::LINE_AA);
        cv::line(annotated, item.corners[1], item.corners[3], color, 1, cv::LINE_AA);

        std::string id_text = cv::format("#%d %s", item.instance_id,
                                         item.has_alert ? "ALERT" : "OK");
        // 中心两行标注（实例号/状态 + 对角线长度），贴近图边时钳位在图内
        int baseline = 0;
        const cv::Size id_size = cv::getTextSize(
            id_text, cv::FONT_HERSHEY_SIMPLEX, 0.6, 2, &baseline);
        std::string diag_text = cv::format("d0=%.1f d1=%.1f diff=%.1f%%",
            item.diagonal0, item.diagonal1, item.diagonal_diff_ratio * 100.f);
        if (diag_tol > 0.f && item.diagonal_diff_ratio > diag_tol) {
            diag_text += " DIFF!";
        }
        const cv::Size diag_size = cv::getTextSize(
            diag_text, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);
        int text_w = std::max(id_size.width, diag_size.width);
        cv::Point text_org(static_cast<int>(center.x) - text_w / 2,
                           static_cast<int>(center.y + 5.f));
        text_org.x = std::max(4, std::min(text_org.x,
            annotated.cols - text_w - 4));
        text_org.y = std::max(id_size.height + 4, std::min(text_org.y,
            annotated.rows - diag_size.height - id_size.height - 6));

        cv::putText(annotated, id_text,
                    cv::Point(text_org.x, text_org.y),
                    cv::FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv::LINE_AA);
        // 中心第二行：两条对角线长度与差占比；启用判定且超差时追加 DIFF! 标记
        cv::putText(annotated, diag_text,
                    cv::Point(text_org.x, text_org.y + id_size.height + 4),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv::LINE_AA);
    }

    return annotated;
}

// 归一为 3 通道 BGR，供结果图拼接（灰度/4通道/3通道通吃；空图返回空）(同 tiangangfujian)
static cv::Mat toBgrImage(const cv::Mat& img)
{
    if (img.empty()) return cv::Mat();
    if (img.channels() == 1) {
        cv::Mat bgr;
        cv::cvtColor(img, bgr, cv::COLOR_GRAY2BGR);
        return bgr;
    }
    if (img.channels() == 4) {
        cv::Mat bgr;
        cv::cvtColor(img, bgr, cv::COLOR_BGRA2BGR);
        return bgr;
    }
    return img;
}

// 等比缩放到指定高度（宽按比例），空图返回空 (同 tiangangfujian)
static cv::Mat scaleToHeight(const cv::Mat& img, int h)
{
    if (img.empty() || h <= 0) return cv::Mat();
    if (img.rows == h) return img.clone();
    int w = std::max(1, static_cast<int>(std::round(img.cols * static_cast<double>(h) / img.rows)));
    cv::Mat out;
    cv::resize(img, out, cv::Size(w, h), 0, 0, cv::INTER_LINEAR);
    return out;
}

cv::Mat OcrTfWgPipeline::createAnnotatedImage(
    const cv::Mat& src_img,
    const std::vector<OcrTfWgSectionResult>& sections,
    const std::vector<OcrTfWgRoiDraw>& rois)
{
    cv::Mat annotated = src_img.clone();

    // 层0: 检测区域（ROI 多边形/矩形，clamp 后实际推理范围）：黄色闭合折线 +
    // 左上角 roiN 标注（配置了 ROI 才画）
    drawRoiRegions(annotated, rois);

    // 层1: 左上角结果文字（每个断面一行，从上到下，红色大字）；
    // 超宽时右侧加宽画布（同 tiangangfujian 层2）
    {
        const double fs = 4.5;      // 字号（加大）
        const int thick = 11;
        const int line_gap = 140;   // 行距
        int max_need_w = 0;
        for (const auto& s : sections) {
            if (s.ocr_text.empty()) continue;
            max_need_w = std::max(max_need_w,
                cv::getTextSize(s.ocr_text, cv::FONT_HERSHEY_SIMPLEX, fs, thick, nullptr).width);
        }
        if (max_need_w + 40 > annotated.cols) {
            cv::copyMakeBorder(annotated, annotated, 0, 0, 0,
                               max_need_w + 40 - annotated.cols,
                               cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
        }
        int text_y = 120;
        for (const auto& s : sections) {
            if (s.ocr_text.empty()) continue;
            if (text_y <= annotated.rows) {
                cv::putText(annotated, s.ocr_text, cv::Point(20, text_y),
                            cv::FONT_HERSHEY_SIMPLEX, fs, cv::Scalar(0, 0, 255), thick);
            }
            text_y += line_gap;
        }
    }

    // 层2: 底部新增"字符片段方向矫正前/后"对照面板（同 tiangangfujian 层3）。
    // 所有断面的字符排在同一对 before/after 行中，每列一个字符并标注断面号。
    struct PanelCharRef {
        int sec_index;   // 断面下标（0 基）
        int char_index;  // 断面内字符下标（0 基）
    };
    std::vector<PanelCharRef> refs;
    for (int si = 0; si < (int)sections.size(); si++) {
        for (int ci = 0; ci < (int)sections[si].chars.size(); ci++) {
            refs.push_back({si, ci});
        }
    }

    if (!refs.empty()) {
        const int N = (int)refs.size();
        const int gap = 8;         // 列间距/边距
        const int pad = 4;         // 列内左右留白
        const int label_h = 40;    // 每行缩略图下方标注高度（两行：文本信息 + y 排查信息）
        const int title_h = 32;    // 顶部标题行高
        const int left_w = 90;     // 左侧 before/after 行标签列宽
        const double label_fs = 0.5;

        // 按参考高度估算各列宽比，用于按字符数自适应缩略图高度
        auto charAt = [&](int k) -> const OcrTfWgCharResult& {
            return sections[refs[k].sec_index].chars[refs[k].char_index];
        };
        std::vector<double> col_aspect(N, 0.0);
        for (int k = 0; k < N; ++k) {
            cv::Mat b = toBgrImage(charAt(k).image_before_flip);
            cv::Mat a = toBgrImage(charAt(k).image_after_flip);
            double ab = b.empty() ? 1.0 : static_cast<double>(b.cols) / b.rows;
            double aa = a.empty() ? 1.0 : static_cast<double>(a.cols) / a.rows;
            col_aspect[k] = std::max(ab, aa);
        }
        double aspect_sum = std::accumulate(col_aspect.begin(), col_aspect.end(), 0.0);
        int target_w = std::max(annotated.cols, 640);
        int avail = target_w - left_w - N * gap - N * 2 * pad;
        int th = (aspect_sum > 0.0)
                     ? static_cast<int>(std::floor(avail / aspect_sum))
                     : 100;
        th = std::max(24, std::min(160, th));   // 字符越多 -> 越小；越少 -> 越大

        // 面板尺寸
        std::vector<int> col_w(N, 0);
        int content_w = 0;
        for (int k = 0; k < N; ++k) {
            col_w[k] = std::max(1, static_cast<int>(std::round(col_aspect[k] * th))) + 2 * pad;
            content_w += col_w[k];
        }
        int panel_w = std::max(annotated.cols, left_w + content_w + (N + 1) * gap);
        int row_h = th + label_h;
        int panel_h = title_h + 2 * row_h + gap;

        // 标题行：右侧追加各断面方向判定结果（投票纠正时标 fix）、排序方向、判定依据与票数
        const std::string title = "char segments (before / after direction flip)";
        std::string dir_info = "dir:";
        std::string order_info;
        std::string vote_info;
        for (int si = 0; si < (int)sections.size(); si++) {
            dir_info += cv::format(" s%d=%d%s", si + 1, sections[si].direction_flag,
                                   sections[si].dir_fixed ? "(fix)" : "");
            order_info += cv::format(" s%d=%s", si + 1,
                sections[si].direction_flag == 180 ? "desc" : "asc");
            if (sections[si].vote_total > 0) {
                vote_info += cv::format(" s%d=%d/%d", si + 1,
                    sections[si].direction_flag == 180 ? sections[si].vote_180
                                                       : sections[si].vote_0,
                    sections[si].vote_total);
            }
        }
        dir_info += "  order:" + order_info;
        dir_info += "  basis: ";
        dir_info += direction_cls_ ? "model" : "geometry";
        if (!vote_info.empty()) dir_info += "  vote:" + vote_info;
        int title_w = cv::getTextSize(title, cv::FONT_HERSHEY_SIMPLEX, 0.7, 2, nullptr).width;
        int dir_w = cv::getTextSize(dir_info, cv::FONT_HERSHEY_SIMPLEX, 0.7, 2, nullptr).width;
        panel_w = std::max(panel_w, 10 + title_w + 30 + dir_w + 10);

        cv::Mat panel(panel_h, panel_w, CV_8UC3, cv::Scalar(20, 20, 20));

        cv::putText(panel, title, cv::Point(10, title_h - 9),
                    cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 255, 255), 2);
        cv::putText(panel, dir_info, cv::Point(10 + title_w + 30, title_h - 9),
                    cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 165, 255), 2);

        auto putThumb = [&](const cv::Mat& raw, int col_x, int col_wi, int row_y) {
            cv::Mat bgr = toBgrImage(raw);
            if (bgr.empty()) return;
            cv::Mat s = scaleToHeight(bgr, th);
            if (s.cols > col_wi - 2 * pad) {
                cv::resize(s, s, cv::Size(col_wi - 2 * pad, th));
            }
            int cx = col_x + (col_wi - s.cols) / 2;
            cx = std::max(col_x, std::min(cx, col_x + col_wi - s.cols));
            cv::Rect dst(cx, row_y, s.cols, s.rows);
            dst &= cv::Rect(0, 0, panel.cols, panel.rows);
            if (dst.area() <= 0) return;
            s(cv::Rect(0, 0, dst.width, dst.height)).copyTo(panel(dst));
        };

        const int row0_y = title_h;
        const int row1_y = title_h + row_h;
        // 行标签（Hershey 不支持中文，用英文）
        cv::putText(panel, "before", cv::Point(10, row0_y + th / 2 + 6),
                    cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 200, 255), 1);
        cv::putText(panel, "after", cv::Point(10, row1_y + th / 2 + 6),
                    cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 200, 255), 1);

        int x = left_w + gap;
        for (int k = 0; k < N; ++k) {
            const OcrTfWgCharResult& ch = charAt(k);
            cv::rectangle(panel, cv::Rect(x, row0_y, col_w[k], th), cv::Scalar(80, 80, 80), 1);
            cv::rectangle(panel, cv::Rect(x, row1_y, col_w[k], th), cv::Scalar(80, 80, 80), 1);
            putThumb(ch.image_before_flip, x, col_w[k], row0_y);
            putThumb(ch.image_after_flip, x, col_w[k], row1_y);
            // 标注两行：
            //   1) 断面号_序号 + OCR 文本 + 方向标志 + 置信度（最终方向/反方向，*=反向更高）
            //   2) 排序排查信息：矫正后 center_y（排序键）/ 矫正前 orig_center_y
            std::string conf_lab = cv::format("c%.2f", ch.ocr_confidence);
            if (ch.flip_retried && ch.retry_confidence >= 0.f) {
                conf_lab += cv::format("/%.2f", ch.retry_confidence);
            }
            std::string lab = cv::format("s%d_t%d \"%s\" d%d %s%s",
                refs[k].sec_index + 1, refs[k].char_index + 1,
                ch.ocr_text.c_str(), ch.direction_flag, conf_lab.c_str(),
                ch.retry_won ? " *" : "");
            cv::putText(panel, lab, cv::Point(x, row1_y + th + 14),
                        cv::FONT_HERSHEY_SIMPLEX, label_fs, cv::Scalar(0, 255, 0), 1);
            std::string y_lab = cv::format("y=%d orig_y=%d",
                ch.center_y, static_cast<int>(std::round(ch.orig_center_y)));
            cv::putText(panel, y_lab, cv::Point(x, row1_y + th + 31),
                        cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(180, 180, 180), 1);
            x += col_w[k] + gap;
        }

        // 拼到结果图底部（宽度取二者较大者，避免超出）
        cv::Mat annotated_bgr = toBgrImage(annotated);
        int out_w = std::max(annotated_bgr.cols, panel_w);
        int out_h = annotated_bgr.rows + panel_h;
        cv::Mat out(out_h, out_w, CV_8UC3, cv::Scalar(0, 0, 0));
        annotated_bgr.copyTo(out(cv::Rect(0, 0, annotated_bgr.cols, annotated_bgr.rows)));
        panel.copyTo(out(cv::Rect(0, annotated_bgr.rows, panel_w, panel_h)));
        annotated = out;
    }

    return annotated;
}

} // namespace Pipeline
} // namespace JHDeepCore
