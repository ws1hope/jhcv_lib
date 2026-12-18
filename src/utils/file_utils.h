#pragma once

#include <array>
#include <string>
#include <vector>
#include <fstream>

namespace JHDeepCore {

struct ServerConfig {
    std::string host = "0.0.0.0";
    int port = 8080;
    std::string result_dir = "D:\\CharacterDetect\\result";
    std::string split_dir = "D:\\CharacterDetect\\result_split";
    std::string log_dir = "visual_logs";
    std::string label_detect_model;
    std::string char_detect_model;
    std::string ocr_rec_model;
    std::string ocr_rec_label;
    std::string device = "cuda";
};

struct TiebiaoServerConfig {
    std::string service_name = "tiebiao";
    std::string host = "0.0.0.0";
    int port = 8081;
    std::string result_dir = "D:\\TiebiaoResult";
    std::string split_dir = "D:\\TiebiaoSplit";
    std::string log_dir = "D:\\TiebiaoLog";
    std::string label_seg_model;
    std::string char_seg_model;
    std::string ocr_model;
    std::string ocr_label;
    std::string direction_cls_model;
    std::string device = "cuda";
};

struct TiebiaoConfig {
    std::string label_seg_model;
    std::string char_seg_model;
    std::string ocr_model;
    std::string ocr_label;
    std::string direction_cls_model;
    std::string device;
    // 方向分类判为"翻转(180)"时的置信度阈值；>0 时低于该值不翻转。0=不过滤(默认,保持原行为)
    float dir_flip_conf_threshold = 0.0f;
};

struct DispatchServerConfig {
    std::string service_name = "dispatch";
    std::string host = "0.0.0.0";
    int port = 8082;
    std::string result_dir = "D:\\DispatchResult";
    std::string log_dir = "dispatch_logs";
    std::string dispatch_classifier_model;
    std::string dispatch_classifier_label;
    float confidence_threshold = 0.8f;
    std::string default_branch = "dabang";
    std::string dabang_config;
    std::string tiebiao_config;
    std::string device = "cuda";
};

struct ZbhcServerConfig {
    std::string service_name = "zbhc";
    std::string host = "0.0.0.0";
    int port = 8083;
    std::string result_dir = "D:\\ZbhcResult";
    std::string split_dir = "D:\\ZbhcSplit";
    std::string log_dir = "D:\\ZbhcLog";
    std::string char_crop_dir;   // 为空时不保存字符裁剪图
    std::string det1_model;
    std::string det2_model;
    std::string seg_model;
    std::string ocr_model;
    std::string ocr_label;
    std::string direction_cls_model;
    std::string device = "cuda";
    // 最终识别串第 3 位(index 2)识别为 '8' 时改为 '5'（false 默认关闭）
    bool third_char_8_to_5 = false;
    // 炉号纠错总开关：HTTP 传入 >=8 位 heat_number 时用于字符定朝向 + 覆盖纠错 + 片段重排
    // （false 默认关闭，忽略 heat_number，走无炉号通用路径）
    bool use_heat_number = false;
};

struct LuqianServerConfig {
    std::string service_name = "luqian";
    std::string host = "0.0.0.0";
    int port = 8085;
    std::string result_dir = "D:\\LuqianResult";
    std::string split_dir = "D:\\LuqianSplit";
    std::string log_dir = "D:\\LuqianLog";
    std::string char_crop_dir;   // 为空时不保存字符裁剪图
    std::string det_model;       // 目标检测(单级)
    std::string seg_model;       // 实例分割
    std::string ocr_model;
    std::string ocr_label;
    std::string ocr_model2;      // 二次识别 OCR 模型（为空则不启用二次识别）
    std::string ocr_label2;      // 二次识别 OCR 解码字典（为空则回退 ocr_label）
    std::string direction_cls_model;
    std::string device = "cuda";
};

struct XintiangangServerConfig {
    std::string service_name = "xintiangang";
    std::string host = "0.0.0.0";
    int port = 8086;
    std::string result_dir = "D:\\CharacterDetect\\result";
    std::string log_dir = "D:\\CharacterDetect\\log";
    std::string crop_dir;        // 为空时不保存检测框裁剪图
    std::string det_model;       // 目标检测模型
    std::string ocr_model;       // OCR 识别模型
    std::string ocr_label;       // OCR 字典
    std::string direction_cls_model;  // 字符方向分类模型（class_id 0=正向,1=翻转180°）；为空则不启用
    std::string device = "cuda";
    // OCR 识别置信度阈值：整框平均字符置信度低于该值的框不输出文本（默认 0.5）
    float ocr_score_threshold = 0.5f;
    // 有效识别的最少数字位数：OCR 拼接结果数字个数少于该值时按未检测出目标
    // 处理（rec_state_flag=NG、all_results=""、不画框、不存裁剪图）；<=0 关闭检查
    int min_rec_chars = 4;
};

// 单个工位的有效检测范围：station_id -> N 点多边形顶点（图像坐标）
struct HuaxinValidRoi {
    std::string station_id;
    std::vector<std::array<int, 2>> points;  // >=3 点才启用
};

struct HuaxinServerConfig {
    std::string service_name = "huaxin";
    std::string host = "0.0.0.0";
    int port = 8087;
    std::string url_path = "/";  // HTTP POST 端点路径，完全由 config 定义（如 "/" 或 "/huaxin"）
    std::string log_dir = "D:\\CharacterDetect\\log";
    std::string det1_model;      // 第一个目标检测模型（定位；蓝区内捕获后跨帧跟踪）
    std::string det2_model;      // 第二个目标检测模型（铸坯端面识别）
    std::string device = "cuda";
    // 有效检测范围（按工位区分，station_id 匹配请求里的 station_id）：
    // 无跟踪目标时，从中心点落在对应多边形（蓝色区域）内的 det1 框取最左者捕获；
    // 捕获后跨帧跟踪，不再要求仍在多边形内，直到 det2 检测不到
    std::vector<HuaxinValidRoi> valid_rois;
    // 目标运动方向累计：仅比较跟踪目标框中心 x 相对基准点的位移。
    // 同向移动累计，反向清空重计，静止帧不打断；目标消失（det2 无结果/det1 匹配不到）
    // 的那一帧才输出 forward/back。
    bool motion_enable = true;
    int motion_min_move_px = 10;
    int motion_reset_timeout_ms = 3000;
    int motion_max_jump_px = 200;  // 跨帧跟踪匹配的最大中心距离（px）
};

// 单个工位的有效检测范围：station_id -> N 点多边形顶点（图像坐标）
struct FeigangcaoValidRoi {
    std::string station_id;
    std::vector<std::array<int, 2>> points;  // >=3 点才启用
};

// feigangcao 配置：定位模型（取置信度最高的框）+ OCR 识别模型
struct FeigangcaoServerConfig {
    std::string host = "127.0.0.1";
    int port = 7012;
    std::string url_path = "/feigangrec";  // HTTP POST 端点
    std::string log_dir = "D:\\FeigangcaoLog";
    std::string det_crop_dir;    // 定位框裁剪图保存目录（为空则存到输入图目录 results 下）
    std::string ocr_crop_dir;    // OCR 输入裁剪图保存目录（为空则存到输入图目录 results 下）
    std::string det_model;       // 定位模型（目标检测）
    std::string ocr_model;       // OCR 识别模型
    std::string ocr_label;       // OCR 字典文件（必须提供，空字典会输出 "?"）
    std::string device = "cuda";
    // 定位框置信度门槛：选出的最高置信度框低于此值时不送 OCR 模型（0 = 不启用）
    float det_conf_threshold = 0.0f;
    // OCR 识别置信度阈值：平均字符置信度低于该值时不输出文本（默认 0.5）
    float ocr_score_threshold = 0.5f;
    // 有效检测范围（按工位区分，station_id 匹配请求里的 station_id）：
    // 取最高置信度框后，其中心点在对应多边形内才送 OCR；
    // 不配置本项或 station_id 无匹配则不做范围过滤（全局检测）。
    std::vector<FeigangcaoValidRoi> valid_rois;
};

struct GuokuacheServerConfig {
    std::string service_name = "guokuache";
    std::string host = "0.0.0.0";
    int port = 8088;
    std::string result_dir = "D:\\CharacterDetect\\result";
    std::string log_dir = "D:\\CharacterDetect\\log";
    std::string crop_dir;        // 为空时不保存 det1 框裁剪图
    std::string det1_model;      // 第一个目标检测模型（定位，取最左框）
    std::string det2_model;      // 第二个目标检测模型（检出框按 Z 型排序后逐框送 OCR）
    std::string ocr_model;       // OCR 识别模型
    std::string ocr_label;       // OCR 字典
    std::string device = "cuda";
};

// tiangangfujian 配置：断面定位(目标检测) -> 逐断面字符实例分割+角度矫正 -> 方向分类矫正 0 度 -> OCR
struct TiangangfujianServerConfig {
    std::string service_name = "tiangangfujian";
    std::string host = "0.0.0.0";
    int port = 8090;
    std::string result_dir = "D:\\CharacterDetect\\result";
    std::string log_dir = "D:\\CharacterDetect\\log";
    std::string section_crop_dir;     // 断面框裁剪图保存目录（为空则不保存）
    std::string char_crop_dir;        // 方向矫正后字符裁剪图保存目录（为空则不保存）
    std::string det_model;            // 断面定位模型（目标检测）
    std::string char_seg_model;       // 字符实例分割模型
    std::string direction_cls_model;  // 字符方向分类模型（class_id 0=正向,1=翻转180°）
    std::string ocr_model;            // OCR 识别模型
    std::string ocr_label;            // OCR 字典
    // 方向分类判为"翻转(180)"时的置信度阈值；>0 时低于该值不翻转。0=不过滤(默认,同 tiebiao)
    float dir_flip_conf_threshold = 0.0f;
    // OCR 纠错开关：每段结果第 3 位固定 'T'；第 11 位限定 A/W/X，识别为其他字符（如 K）改为 'X'
    bool char_correction = false;
    // 字符重复定位去重开关：同一字符区域被定位为两个几乎重合的框时，保留置信度高的那个
    bool char_dedup = true;
    // 断面前缀投票纠错开关：检测出多个断面时，各断面 OCR 文本前 10 位逐位按多数投票统一
    bool prefix_correction = true;
    std::string device = "cuda";
    // 全局固定检测区域：roi1、roi2… [[x1,y1],[x2,y2]] 两点正矩形；不配置则整图检测
    std::vector<std::array<int, 4>> rois;
};

// fujian 单工位配置：模型 + ROI 列表（heat_num 定位数字决定用第几个，数量不限）
struct FujianStationConfig {
    int station_id = 0;
    std::string det_model_path;   // 实例分割模型（检出字符实例）
    std::string rec_model_path;   // OCR 识别模型
    std::string rec_label_path;   // OCR 解码字典
    // [[x1,y1],[x2,y2]] 两点正矩形 -> x,y,w,h，按 roi1、roi2… 顺序加载
    std::vector<std::array<int, 4>> rois;
};struct FujianServerConfig {
    std::string service_name = "fujian";
    std::string host = "0.0.0.0";
    int port = 8089;
    std::string result_dir = "D:\\FujianResult";
    std::string log_dir = "D:\\FujianLog";
    std::string roi_crop_dir;     // 为空时不保存 ROI 裁剪图
    std::string char_crop_dir;    // 为空时不保存字符裁剪图
    std::string device = "cuda";
    std::vector<FujianStationConfig> stations;
};

// ocr_tf_wg 任务 ROI：roi1、roi2…（数量不限）
// 每个 roi 为顶点序列 [[x1,y1],[x2,y2],...]：
//   2 点 = 两点正矩形（兼容旧格式）；>=3 点 = 任意多边形（按顶点顺序闭合，
//   裁剪时取外接矩形、多边形外像素置黑）
struct OcrTfWgRoi {
    std::vector<std::array<int, 2>> points;  // 顶点序列（数量 >= 2）
};
struct OcrTfWgTaskRoi {
    std::vector<OcrTfWgRoi> rois;
};

// ocr_tf_wg 单工位 ROI：工位 -> 任务（penma 喷号 / tuofang 脱方 / wangang 弯钢）
struct OcrTfWgStationRoi {
    std::string station_id;   // east_detect / west_detect
    OcrTfWgTaskRoi penma;
    OcrTfWgTaskRoi tuofang;
    OcrTfWgTaskRoi wangang;
};

// ocr_tf_wg 配置：喷号 OCR（ROI/整图直进 -> 字符实例分割+角度矫正 -> 方向分类 -> OCR，
// 无断面检测模型）+ 脱方检测（语义分割 -> 四边直线拟合 -> 四角内角直角判定
// + 对角线差判定）和弯钢检测（语义分割 + 端部滑窗判定）
struct OcrTfWgServerConfig {
    std::string service_name = "ocr_tf_wg";
    std::string host = "0.0.0.0";
    int port = 8095;
    std::string result_dir = "D:\\OcrTfWg\\result";
    std::string log_dir = "D:\\OcrTfWg\\log";
    std::string ocr_section_crop_dir;     // penma OCR 断面(ROI)裁剪图保存目录（为空则不保存；
                                          // 兼容旧键 section_crop_dir）
    std::string tuofang_section_crop_dir; // 脱方 ROI 裁剪图保存目录（为空则不保存）
    std::string wangang_section_crop_dir; // 弯钢 ROI 裁剪图保存目录（为空则不保存）
    std::string char_crop_dir;            // 方向矫正后字符裁剪图保存目录（为空则不保存，仅 penma OCR）
    std::string char_seg_model;       // 字符实例分割模型
    std::string direction_cls_model;  // 字符方向分类模型（class_id 0=正向,1=翻转180°）
    std::string ocr_model;            // OCR 识别模型
    std::string ocr_label;            // OCR 字典
    std::string tuofang_model;        // 脱方分割模型（为空则脱方任务恒返回 NA，行为同未上线）
    std::string tuofang_label;        // 脱方分割字典（可选）
    std::string wangang_model;        // 弯钢二类分割模型（空值返回 NA）
    int tuofang_target_class_id = 1;  // 脱方目标类别 id（分割 mask 中参与直角检测的类别）
    // 脱方直角容差（°）：断面内角偏离 90° 超过该值判为脱方告警
    float tuofang_angle_tolerance_deg = 8.0f;
    // 脱方对角线差判定：|d0-d1|/max(d0,d1) 超过该比例也判脱方告警；0=不启用
    float tuofang_diagonal_diff_tolerance = 0.05f;
    // 方向分类（取面积最大的字符片段送模型一次）判为"翻转(180)"时的置信度阈值；
    // >0 时低于该值按 0 度处理。0=不过滤(默认)
    float dir_flip_conf_threshold = 0.0f;
    // OCR 纠错开关：每段结果第 3 位固定 'T'；第 11 位限定 A/W/X，识别为其他字符（如 K）改为 'X'
    bool char_correction = false;
    // 方向 OCR 投票开关：该值 >0 时，每个字符片段同时按 0°/180° 两个方向各识别一次，
    // 用两次识别的置信度投票纠正方向分类模型的结论（再按最终方向排序拼接）；
    // 具体数值不参与计算，只作开关。
    // 0=不启用(默认)：只按方向模型/几何规则的方向识别一次，行为与旧版本一致
    float ocr_flip_retry_conf_threshold = 0.0f;
    // 字符重复定位去重开关：同一字符区域被定位为两个几乎重合的框时，保留置信度高的那个
    bool char_dedup = true;
    // 断面前缀投票纠错开关：检测出多个断面时，各断面 OCR 文本前 10 位逐位按多数投票统一
    bool prefix_correction = true;
    std::string device = "cuda";
    // 检测区域（按工位与任务区分）：east_detect/west_detect -> penma/tuofang/wangang -> roiN；
    // 对应工位或任务未配置时整图检测
    std::vector<OcrTfWgStationRoi> station_rois;
};

struct ZbsltjServerConfig {
    std::string service_name = "zbsltj";
    std::string host = "127.0.0.1";
    int port = 7903;
    std::string result_dir = "D:\\ZbsltjResult";
    std::string log_dir = "D:\\ZbsltjLog";
    std::string billet_det_model;
    std::string char_seg_model;
    std::string ocr_model;
    std::string ocr_label;
    std::string device = "cuda";
};

// tedai_juanqu 单相机配置：每相机一个专属检测模型（旧服务按 camera_id 下标选模型）
struct TedaiJuanquCameraConfig {
    int camera_id = 0;
    std::string det_model;
    // 该相机生效的入口圈半径（qishi 到圈边距离，px）。<=0 表示未配置，
    // 回退到 events.entry_radius_px 全局默认
    int entry_radius_px = -1;
    // 该相机进入判定模式：cross=入口圈轨迹跨线（默认）；appear=区域内出现
    // 卷即报 enter（下卷工位，卷无跨边过程）。空串回退到 events.entry_mode
    std::string entry_mode;
};

// tedai_juanqu 盘卷进入区域事件（HTTP events）配置
struct TedaiJuanquEventConfig {
    bool enable = true;          // 总开关
    bool draw_debug = true;      // 在结果图上绘制进入状态与判定信息
    int entry_radius_px = 120;   // 入口圈半径（qishi 到圈边，px）；cameras 里可按相机覆盖
    std::string entry_mode = "cross";  // 进入判定模式：cross=跨线进入；appear=区域内出现卷即报
    int dedup_frames = 5;        // leave 位置缓存的请求数
    int track_timeout_ms = 5000; // 相机超过该时长未参与请求则重建基线
    int match_radius_px = 150;   // 跨请求连续性匹配阈值
    int max_missed = 2;          // 轨迹连续未匹配多少次后淘汰
};

struct TedaiJuanquMotionConfig {
    bool draw = true;
    int jitter_px = 8;
    int move_px = 16;
    int confirm_samples = 3;
    int stop_ms = 1000;
    int timeout_ms = 5000;
    int match_radius_px = 150;
    int max_missed = 2;
};

struct TedaiJuanquServerConfig {
    std::string service_name = "tedai_juanqu";
    std::string host = "127.0.0.1";
    int port = 8100;
    std::string url_path = "/tedai_panjuan_detect";  // HTTP POST 端点
    std::string result_dir = "E:\\JuanquGenzong\\location";
    std::string log_dir = "E:\\JuanquGenzong\\log";
    std::string liuzhi_roi_file = "camera_liuzhi_roi.json";  // 各相机三区域多边形配置
    std::string classify_model;  // camera 5 下卷工位分类模型（out2_classify.onnx）
    // camera 5 工位分类模型开关（默认 false）。true 时需同时配置 classify_model，
    // 否则该开关无效并回退为关闭行为（see TedaiJuanquPipeline）
    bool enable_classify = false;
    // 调试日志开关（默认 false）：开启后除现有 algorithm.txt 外，额外写一份
    // 分阶段 JSONL（每相机每请求一行），用于跨帧归因「目标丢失」。关闭时
    // 行为与输出与现状完全一致。
    bool debug_log_enable = false;
    std::string device = "cuda";
    std::vector<TedaiJuanquCameraConfig> cameras;
    TedaiJuanquEventConfig events;
    TedaiJuanquMotionConfig motion;
};

struct ZbsltjConfig {
    std::string billet_det_model;
    std::string char_seg_model;
    std::string ocr_model;
    std::string ocr_label;
    std::string device;
};

struct GxJingzhengServerConfig {
    std::string service_name = "gx_jingzheng";
    std::string host = "0.0.0.0";
    int port = 8084;
    std::string result_dir = "D:\\GxJingzhengResult";
    std::string split_dir = "D:\\GxJingzhengSplit";
    std::string log_dir = "D:\\GxJingzhengLog";
    std::string char_crop_dir;   // 为空时不保存字符裁剪图（仅 zifu 分支）
    // 定位模型 (object detection)
    std::string dingwei_model;
    std::string dingwei_label;
    // 语义分割模型 (pm_yb_dw.onnx, 3 classes: back_ground/gangbiao/zifu)
    std::string seg_model;
    std::string seg_label;
    // zifu 分支
    std::string direction_cls_model;
    std::string ocr_model;
    std::string ocr_label;
    // gangbiao 分支 — 复用 tiebiao 的 pipeline
    std::string tiebiao_config;
    // zifu 类别名 (默认 "zifu"), gangbiao 类别名 (默认 "gangbiao")
    std::string zifu_class_name = "zifu";
    std::string gangbiao_class_name = "gangbiao";
    std::string device = "cuda";
};


} // namespace JHDeepCore

class FileHelper {
public:
    FileHelper() = delete;

    static JHDeepCore::ServerConfig loadConfig(const std::string& config_path);

    static JHDeepCore::TiebiaoServerConfig loadTiebiaoConfig(const std::string& config_path);

    static JHDeepCore::DispatchServerConfig loadDispatchConfig(const std::string& config_path);

    static JHDeepCore::ZbhcServerConfig loadZbhcConfig(const std::string& config_path);

    static JHDeepCore::LuqianServerConfig loadLuqianConfig(const std::string& config_path);

    static JHDeepCore::XintiangangServerConfig loadXintiangangConfig(const std::string& config_path);

    static JHDeepCore::HuaxinServerConfig loadHuaxinConfig(const std::string& config_path);

    static JHDeepCore::FeigangcaoServerConfig loadFeigangcaoConfig(const std::string& config_path);

    static JHDeepCore::GuokuacheServerConfig loadGuokuacheConfig(const std::string& config_path);

    static JHDeepCore::TiangangfujianServerConfig loadTiangangfujianConfig(const std::string& config_path);

    static JHDeepCore::OcrTfWgServerConfig loadOcrTfWgConfig(const std::string& config_path);

    static JHDeepCore::FujianServerConfig loadFujianConfig(const std::string& config_path);

    static JHDeepCore::TedaiJuanquServerConfig loadTedaiJuanquConfig(const std::string& config_path);

    static JHDeepCore::ZbsltjServerConfig loadZbsltjConfig(const std::string& config_path);

    static JHDeepCore::GxJingzhengServerConfig loadGxJingzhengConfig(const std::string& config_path);

    static std::vector<std::string> splitStringByCsharp(const std::string& str);

    static bool ensureDirectoryExists(const std::string& path);

    static void writeLog(std::ofstream& fout, const std::string& msg);

    static void createSplitDirectories(const std::string& split_dir, int station_id, const tm* t);
};
