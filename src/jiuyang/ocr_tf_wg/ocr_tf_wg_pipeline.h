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
namespace inference {
class OnnxInference;
}
namespace Pipeline {

// 断面内单个矫正后字符片段 + OCR 结果
struct OcrTfWgCharResult {
    cv::Rect bbox_on_rotated;      // 字符框在矫正图上的 ROI
    cv::Mat image_before_flip;     // 方向矫正前（旋转矫正后的原始字符 crop）
    cv::Mat image_after_flip;      // 方向矫正后（实际送 OCR 的字符 crop）
    int direction_flag = 0;        // 所属断面最终方向（0 或 180）
    std::string ocr_text;          // 该字符识别结果（取最终方向那一版）
    float ocr_confidence = 0.f;    // 最终方向（实际送 OCR 方向）的置信度
    float retry_confidence = -1.f; // 反方向(180°相悖)的置信度；-1=未识别该方向
    bool flip_retried = false;     // 是否也识别了反方向（ocr_flip_retry_conf_threshold>0）
    bool retry_won = false;        // 反方向置信度高于最终方向（该块与断面方向不一致）
    int center_y = 0;              // 矫正后字符中心 y（阅读顺序排序键）
    float orig_center_y = 0.f;     // 矫正前字符中心 y（仅展示/排查用）
};

// 单个断面结果（penma 无断面检测模型，断面即配置的 ROI 区域本身；未配置 ROI 时为整图）
struct OcrTfWgSectionResult {
    cv::Rect bbox_on_src;          // 断面区域在原图上的范围（配置 ROI 时即该 ROI 矩形）
    int roi_index = 0;             // 所属全局 ROI 编号（1-N，未配置 ROI 时为 0）
    cv::Mat section_image;         // 断面裁剪图（送字符分割的输入）
    cv::Mat rotated_image;         // 角度矫正后的断面图
    int direction_flag = 0;        // 断面最终方向（0 或 180）
    bool dir_fixed = false;        // 方向是否被 OCR 双向投票纠正过（覆盖了模型结论）
    int vote_180 = 0;              // 支持 180° 的块数
    int vote_0 = 0;                // 支持 0° 的块数
    int vote_total = 0;            // 参与投票的块数（0=未启用双向识别/无可投票块）
    std::vector<OcrTfWgCharResult> chars;  // 按阅读顺序排列（180 度时顺序反转）
    std::string ocr_text;          // 各字符 OCR 结果按顺序拼接
};

// 单图 pipeline 结果
struct OcrTfWgPipelineResult {
    std::vector<OcrTfWgSectionResult> sections;  // 断面按原图 x 从左到右排序
    std::string all_results;       // 各断面 OCR 文本按顺序逗号拼接
    cv::Mat annotated_image;       // 断面框 + OCR 文本 + 字符矫正对照面板的结果图
};

// 脱方检测单个实例结果（角点/角度已含 ROI 偏移，为原图坐标）
struct OcrTfWgTuofangItem {
    int instance_id = 0;
    cv::Point2f corners[4];
    float angles[4] = {0.f, 0.f, 0.f, 0.f};
    bool has_alert = false;        // 内角超差或对角线差超差 -> 脱方告警
    float diagonal0 = 0.f;         // 对角线长度：corners[0]-corners[2]（px）
    float diagonal1 = 0.f;         // 对角线长度：corners[1]-corners[3]（px）
    float diagonal_diff_ratio = 0.f;  // 对角线差占比：|d0-d1|/max(d0,d1)
};

// 单图脱方检测结果
struct OcrTfWgTuofangResult {
    std::vector<OcrTfWgTuofangItem> items;  // 各断面实例（instance_id 全图重新编号）
    std::vector<cv::Mat> section_crops;     // 各实际推理区域（ROI 裁剪图或整图），供裁剪保存
    cv::Mat annotated_image;                // 四边形 + 角度标注结果图
};

// 结果图绘制的检测区域（多边形或矩形，原图坐标）
struct OcrTfWgRoiDraw {
    std::vector<cv::Point> points;  // 多边形顶点（两点矩形展开为 4 角，按闭合折线绘制）
    cv::Rect bounds;                // 外接矩形（clamp 后实际裁剪范围）
};

// 单图弯钢检测结果，图像和 ROI 均采用旋转后的坐标
struct OcrTfWgWangangResult {
    std::vector<cv::Mat> diagnostic_images;
    const char* state_flag = "NA";
    cv::Mat rotated_image;              // 旋转后的整图（east 左转90°/west 右转90°，其余不旋转）
    std::vector<OcrTfWgRoiDraw> rois;   // 旋转后图上的检测区域
    std::vector<cv::Mat> section_crops; // 各 ROI 裁剪图（多边形外像素置黑）
    cv::Mat annotated_image;            // 旋转后整图 + ROI 标注结果图
};

// 喷号 OCR pipeline（无断面检测模型）：penma ROI 裁剪图（未配置 ROI 时整图）直接送
// 字符实例分割+角度矫正 -> 方向分类模型判向（取面积最大的字符片段单次分类；
// 未配置模型时回退几何规则）-> 逐字符 OCR（ocr_flip_retry_conf_threshold>0 时
// 每个片段 0°/180° 各识别一次，用置信度投票纠正方向）-> 按最终方向排序拼接
// -> 纠错/去重/前缀投票
// 另含脱方检测 processTuofang（复用 section_angle 的 SectionAngleChecker，
// 配置 tuofang_model 后生效）
class OcrTfWgPipeline {
public:
    explicit OcrTfWgPipeline(const OcrTfWgServerConfig& config);
    ~OcrTfWgPipeline();

    // station_id：east_detect / west_detect，用于选择 config 中该工位 penma 任务的 ROI；
    // 工位不存在或未配置 ROI 时整图处理
    OcrTfWgPipelineResult process(const std::string& station_id,
                                  const cv::Mat& image, bool verbose = false);

    // 脱方模型是否已配置（决定服务层脱方节点返回真实结果还是 NA 占位）
    bool tuofangEnabled() const;

    // 脱方检测：语义分割 -> 目标类别 mask -> 四边直线拟合 -> 四角内角直角判定
    // （同 nisco_project/section_angle SectionAngleChecker）。
    // 按工位取 config 中该工位 tuofang 任务的 ROI，逐区域推理后角点偏移回原图坐标；
    // 工位不存在或未配置 ROI 时整图推理
    OcrTfWgTuofangResult processTuofang(const std::string& station_id,
                                        const cv::Mat& image, bool verbose = false);

    // 弯钢检测：
    // ① 按工位旋转弯钢相机图：east_detect 左转 90°（逆时针）、west_detect 右转 90°
    //    （顺时针），其余工位不旋转；
    // ② 按旋转后图像坐标配置的 wangang ROI 逐区域裁剪（支持多边形，多边形外像素置黑）；
    // ③ 语义分割后检测坯身全段及头尾局部偏移。未配置 ROI 时检测旋转后整图。
    OcrTfWgWangangResult processWangang(const std::string& station_id,
                                        const cv::Mat& image, bool verbose = false);

private:
    // 单个区域（ROI 裁剪图或整图）直接进字符实例分割并完成判向/OCR：
    // region_offset：该区域在原图上的偏移，用于把区域框映射回原图坐标；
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
    // 取面积最大的字符片段单独送方向分类模型一次（class_id 0=正向,1=翻转180°），
    // 其分类结果作为整个断面的方向；不再逐字符分类投票。
    // dir_flip_conf_threshold > 0 时，翻转判定置信度低于阈值按 0 度处理
    int classifyDirectionByModel(const std::vector<CharCropInfo>& char_crops);

    // 几何规则判向（direction_cls_model 未配置时的回退，同 tiangangfujian）：
    // 3 个字符按定位框 bbox.y 从小到大排列，取各自定位框最长边 max(width, height)：
    //   中间最长边为三者最大且 上 > 下 ->「第二长 最长 最短」-> 0 度
    //   中间最长边为三者最大且 上 < 下 ->「最短 最长 第二长」-> 180 度
    // 其余情况（非 3 个字符 / 中间不是最长 / 上下相等）默认 0 度
    int classifyDirectionByGeometry(const std::vector<CharCropInfo>& char_crops);

    void warmup();
    // 喷号 OCR 结果图绘制（无 det 框层）：检测区域（ROI 多边形/矩形）+ OCR 文本层
    // + 字符矫正对照面板；rois 非空时把各检测区域画成黄色闭合折线 + roiN 标注
    cv::Mat createAnnotatedImage(
        const cv::Mat& src_img,
        const std::vector<OcrTfWgSectionResult>& sections,
        const std::vector<OcrTfWgRoiDraw>& rois = {});

    // 脱方检测结果图绘制：四边形边线 + 角点圆点 + 各角角度文本 + 中心实例号/状态
    // （告警红/正常绿，画法同 seg_angle_test drawItems）；
    // 对角线细线 + 中心第二行标注两条对角线长度与差占比，超容差时追加 DIFF! 标记
    // （diag_tol<=0 不启用对角线判定，仅标注长度）；
    // rois 非空时把各检测区域也画到原图上（黄色闭合折线 + roiN 标注）
    static cv::Mat createTuofangAnnotatedImage(
        const cv::Mat& src_img,
        const std::vector<OcrTfWgTuofangItem>& items,
        const std::vector<OcrTfWgRoiDraw>& rois = {},
        float diag_tol = 0.f);

    std::unique_ptr<InstanceSegmenter> char_seg_;    // 字符实例分割
    std::unique_ptr<Classifier> direction_cls_;      // 字符方向分类（可选）
    std::unique_ptr<OCRRecognizer> ocr_;
    std::unique_ptr<SectionAngleChecker> tuofang_;   // 脱方检测：语义分割+直角判定（可选）
    std::unique_ptr<inference::OnnxInference> wangang_;
    OcrTfWgServerConfig config_;
};

} // namespace Pipeline
} // namespace JHDeepCore
