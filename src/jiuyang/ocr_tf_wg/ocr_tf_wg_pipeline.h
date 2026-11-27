#pragma once

#include <string>
#include <vector>
#include <memory>
#include <opencv2/opencv.hpp>
#include "JHDeepCore.h"
#include "image_utils.h"
#include "file_utils.h"
#include "infer_utils.h"

namespace JHDeepCore {
namespace Pipeline {

// 断面内单个矫正后字符片段 + OCR 结果
struct OcrTfWgCharResult {
    cv::Rect bbox_on_rotated;      // 字符框在矫正图上的 ROI
    cv::Mat image_before_flip;     // 方向矫正前（旋转矫正后的原始字符 crop）
    cv::Mat image_after_flip;      // 方向矫正后（实际送 OCR 的字符 crop）
    int direction_flag = 0;        // 所属断面方向投票结果（0 或 180）
    std::string ocr_text;          // 该字符识别结果
};

// 单个断面结果
struct OcrTfWgSectionResult {
    cv::Rect bbox_on_src;          // 断面框在原图上的 ROI（已含 ROI 区域偏移）
    int roi_index = 0;             // 所属全局 ROI 编号（1-N，未配置 ROI 时为 0）
    std::string class_name;
    float confidence = 0.f;
    int class_id = 0;
    cv::Mat section_image;         // 断面裁剪图（送字符分割的输入）
    cv::Mat rotated_image;         // 角度矫正后的断面图
    int direction_flag = 0;        // 断面方向投票结果（0 或 180）
    std::vector<OcrTfWgCharResult> chars;  // 按阅读顺序排列（180 度时顺序反转）
    std::string ocr_text;          // 各字符 OCR 结果按顺序拼接
};

// 单图 pipeline 结果
struct OcrTfWgPipelineResult {
    std::vector<OcrTfWgSectionResult> sections;  // 断面按原图 x 从左到右排序
    std::string all_results;       // 各断面 OCR 文本按顺序逗号拼接
    cv::Mat annotated_image;       // 断面框 + OCR 文本 + 字符矫正对照面板的结果图
};

// 喷号 OCR pipeline：目标检测定位断面 -> 逐断面字符实例分割+角度矫正
// -> 方向分类模型判向（逐字符分类 + 断面内多数投票；未配置模型时回退几何规则）
// 矫正为 0 度 -> 逐字符 OCR -> 纠错/去重/前缀投票
class OcrTfWgPipeline {
public:
    explicit OcrTfWgPipeline(const OcrTfWgServerConfig& config);

    // station_id：east_detect / west_detect，用于选择 config 中该工位 penma 任务的 ROI；
    // 工位不存在或未配置 ROI 时整图检测
    OcrTfWgPipelineResult process(const std::string& station_id,
                                  const cv::Mat& image, bool verbose = false);

private:
    // 单个区域内检测断面并逐断面处理
    // region_offset：该区域在原图上的偏移，用于把断面框映射回原图坐标；
    // roi_index：全局 ROI 编号（1-N），未配置 ROI 时传 0
    void processRegion(const cv::Mat& region_img,
                       const cv::Point& region_offset,
                       int roi_index,
                       bool verbose,
                       std::vector<OcrTfWgSectionResult>& sections);

    // 字符实例分割 + 断面角度矫正（同 tiangangfujian detectAndRotateChars）
    void detectAndRotateChars(const cv::Mat& section_roi,
                              cv::Mat& rotated_image,
                              std::vector<CharCropInfo>& char_crops);

    // 方向判别（direction_cls_model 已配置时）：
    // 逐字符送方向分类模型（class_id 0=正向,1=翻转180°），断面内多数投票；
    // dir_flip_conf_threshold > 0 时，翻转置信度低于阈值的字符不投翻转票；
    // 无有效投票或平票时默认 0 度
    int classifyDirectionByModel(const std::vector<CharCropInfo>& char_crops);

    // 几何规则判向（direction_cls_model 未配置时的回退，同 tiangangfujian）：
    // 3 个字符按定位框 bbox.y 从小到大排列，取各自定位框最长边 max(width, height)：
    //   中间最长边为三者最大且 上 > 下 ->「第二长 最长 最短」-> 0 度
    //   中间最长边为三者最大且 上 < 下 ->「最短 最长 第二长」-> 180 度
    // 其余情况（非 3 个字符 / 中间不是最长 / 上下相等）默认 0 度
    int classifyDirectionByGeometry(const std::vector<CharCropInfo>& char_crops);

    void warmup();
    cv::Mat createAnnotatedImage(
        const cv::Mat& src_img,
        const std::vector<OcrTfWgSectionResult>& sections);

    std::unique_ptr<Detector> det_;                  // 断面定位（目标检测）
    std::unique_ptr<InstanceSegmenter> char_seg_;    // 字符实例分割
    std::unique_ptr<Classifier> direction_cls_;      // 字符方向分类（可选）
    std::unique_ptr<OCRRecognizer> ocr_;
    OcrTfWgServerConfig config_;
};

} // namespace Pipeline
} // namespace JHDeepCore
