#include "file_utils.h"

#include <algorithm>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>

#ifdef _WIN32
#include <direct.h>
#include <io.h>
#include <windows.h>
#else
#include <unistd.h>
#include <sys/stat.h>
#include <ctime>
#endif

#include <opencv2/imgproc.hpp>

#include <yaml-cpp/yaml.h>

JHDeepCore::ServerConfig FileHelper::loadConfig(const std::string& config_path)
{
    JHDeepCore::ServerConfig cfg;
    YAML::Node node = YAML::LoadFile(config_path);

    if (node["server"]) {
        cfg.host = node["server"]["host"].as<std::string>(cfg.host);
        cfg.port = node["server"]["port"].as<int>(cfg.port);
    }

    if (node["output"]) {
        cfg.result_dir = node["output"]["result_dir"].as<std::string>(cfg.result_dir);
        cfg.split_dir = node["output"]["split_dir"].as<std::string>(cfg.split_dir);
        cfg.log_dir = node["output"]["log_dir"].as<std::string>(cfg.log_dir);
    }

    if (node["models"]) {
        cfg.label_detect_model = node["models"]["label_detect_model"].as<std::string>("");
        cfg.char_detect_model = node["models"]["char_detect_model"].as<std::string>("");
        cfg.ocr_rec_model = node["models"]["ocr_rec_model"].as<std::string>("");
        cfg.ocr_rec_label = node["models"]["ocr_rec_label"].as<std::string>("");
    }

    if (node["inference"]) {
        cfg.device = node["inference"]["device"].as<std::string>("cuda");
    }

    return cfg;
}

JHDeepCore::TiebiaoServerConfig FileHelper::loadTiebiaoConfig(const std::string& config_path)
{
    JHDeepCore::TiebiaoServerConfig cfg;
    YAML::Node node = YAML::LoadFile(config_path);

    if (node["server"]) {
        cfg.service_name = node["server"]["service_name"].as<std::string>(cfg.service_name);
        cfg.host = node["server"]["host"].as<std::string>(cfg.host);
        cfg.port = node["server"]["port"].as<int>(cfg.port);
    }

    if (node["output"]) {
        cfg.result_dir = node["output"]["result_dir"].as<std::string>(cfg.result_dir);
        cfg.split_dir = node["output"]["split_dir"].as<std::string>(cfg.split_dir);
        cfg.log_dir = node["output"]["log_dir"].as<std::string>(cfg.log_dir);
    }

    if (node["models"]) {
        cfg.label_seg_model = node["models"]["label_seg_model"].as<std::string>("");
        cfg.char_seg_model = node["models"]["char_seg_model"].as<std::string>("");
        cfg.ocr_model = node["models"]["ocr_model"].as<std::string>("");
        cfg.ocr_label = node["models"]["ocr_label"].as<std::string>("");
        cfg.direction_cls_model = node["models"]["direction_cls_model"].as<std::string>("");
    }

    if (node["inference"]) {
        cfg.device = node["inference"]["device"].as<std::string>("cuda");
    }

    return cfg;
}

JHDeepCore::DispatchServerConfig FileHelper::loadDispatchConfig(const std::string& config_path)
{
    JHDeepCore::DispatchServerConfig cfg;
    YAML::Node node = YAML::LoadFile(config_path);

    if (node["server"]) {
        cfg.service_name = node["server"]["service_name"].as<std::string>(cfg.service_name);
        cfg.host = node["server"]["host"].as<std::string>(cfg.host);
        cfg.port = node["server"]["port"].as<int>(cfg.port);
    }

    if (node["models"]) {
        cfg.dispatch_classifier_model = node["models"]["dispatch_classifier_model"].as<std::string>("");
        cfg.dispatch_classifier_label = node["models"]["dispatch_classifier_label"].as<std::string>("");
    }

    if (node["dispatch"]) {
        cfg.confidence_threshold = node["dispatch"]["confidence_threshold"].as<float>(cfg.confidence_threshold);
        cfg.default_branch = node["dispatch"]["default_branch"].as<std::string>(cfg.default_branch);
        cfg.dabang_config = node["dispatch"]["dabang_config"].as<std::string>("");
        cfg.tiebiao_config = node["dispatch"]["tiebiao_config"].as<std::string>("");
    }

    if (node["output"]) {
        cfg.result_dir = node["output"]["result_dir"].as<std::string>(cfg.result_dir);
        cfg.log_dir = node["output"]["log_dir"].as<std::string>(cfg.log_dir);
    }

    if (node["inference"]) {
        cfg.device = node["inference"]["device"].as<std::string>("cuda");
    }

    return cfg;
}

JHDeepCore::ZbhcServerConfig FileHelper::loadZbhcConfig(const std::string& config_path)
{
    JHDeepCore::ZbhcServerConfig cfg;
    YAML::Node node = YAML::LoadFile(config_path);

    if (node["server"]) {
        cfg.service_name = node["server"]["service_name"].as<std::string>(cfg.service_name);
        cfg.host = node["server"]["host"].as<std::string>(cfg.host);
        cfg.port = node["server"]["port"].as<int>(cfg.port);
    }

    if (node["output"]) {
        cfg.result_dir = node["output"]["result_dir"].as<std::string>(cfg.result_dir);
        cfg.split_dir = node["output"]["split_dir"].as<std::string>(cfg.split_dir);
        cfg.log_dir = node["output"]["log_dir"].as<std::string>(cfg.log_dir);
        cfg.char_crop_dir = node["output"]["char_crop_dir"].as<std::string>(cfg.char_crop_dir);
    }

    if (node["models"]) {
        cfg.det1_model = node["models"]["det1_model"].as<std::string>("");
        cfg.det2_model = node["models"]["det2_model"].as<std::string>("");
        cfg.seg_model = node["models"]["seg_model"].as<std::string>("");
        cfg.ocr_model = node["models"]["ocr_model"].as<std::string>("");
        cfg.ocr_label = node["models"]["ocr_label"].as<std::string>("");
        cfg.direction_cls_model = node["models"]["direction_cls_model"].as<std::string>("");
    }

    if (node["inference"]) {
        cfg.device = node["inference"]["device"].as<std::string>("cuda");
        cfg.third_char_8_to_5 = node["inference"]["third_char_8_to_5"].as<bool>(false);
        cfg.use_heat_number = node["inference"]["use_heat_number"].as<bool>(false);
    }

    return cfg;
}

JHDeepCore::LuqianServerConfig FileHelper::loadLuqianConfig(const std::string& config_path)
{
    JHDeepCore::LuqianServerConfig cfg;
    YAML::Node node = YAML::LoadFile(config_path);

    if (node["server"]) {
        cfg.service_name = node["server"]["service_name"].as<std::string>(cfg.service_name);
        cfg.host = node["server"]["host"].as<std::string>(cfg.host);
        cfg.port = node["server"]["port"].as<int>(cfg.port);
    }

    if (node["output"]) {
        cfg.result_dir = node["output"]["result_dir"].as<std::string>(cfg.result_dir);
        cfg.split_dir = node["output"]["split_dir"].as<std::string>(cfg.split_dir);
        cfg.log_dir = node["output"]["log_dir"].as<std::string>(cfg.log_dir);
        cfg.char_crop_dir = node["output"]["char_crop_dir"].as<std::string>(cfg.char_crop_dir);
    }

    if (node["models"]) {
        cfg.det_model = node["models"]["det_model"].as<std::string>("");
        cfg.seg_model = node["models"]["seg_model"].as<std::string>("");
        cfg.ocr_model = node["models"]["ocr_model"].as<std::string>("");
        cfg.ocr_label = node["models"]["ocr_label"].as<std::string>("");
        cfg.ocr_model2 = node["models"]["ocr_model2"].as<std::string>("");
        cfg.ocr_label2 = node["models"]["ocr_label2"].as<std::string>("");
        cfg.direction_cls_model = node["models"]["direction_cls_model"].as<std::string>("");
    }

    if (node["inference"]) {
        cfg.device = node["inference"]["device"].as<std::string>("cuda");
    }

    return cfg;
}

JHDeepCore::XintiangangServerConfig FileHelper::loadXintiangangConfig(const std::string& config_path)
{
    JHDeepCore::XintiangangServerConfig cfg;
    YAML::Node node = YAML::LoadFile(config_path);

    if (node["server"]) {
        cfg.service_name = node["server"]["service_name"].as<std::string>(cfg.service_name);
        cfg.host = node["server"]["host"].as<std::string>(cfg.host);
        cfg.port = node["server"]["port"].as<int>(cfg.port);
    }

    if (node["output"]) {
        cfg.result_dir = node["output"]["result_dir"].as<std::string>(cfg.result_dir);
        cfg.log_dir = node["output"]["log_dir"].as<std::string>(cfg.log_dir);
        cfg.crop_dir = node["output"]["crop_dir"].as<std::string>(cfg.crop_dir);
    }

    if (node["models"]) {
        cfg.det_model = node["models"]["det_model"].as<std::string>("");
        cfg.ocr_model = node["models"]["ocr_model"].as<std::string>("");
        cfg.ocr_label = node["models"]["ocr_label"].as<std::string>("");
        cfg.direction_cls_model = node["models"]["direction_cls_model"].as<std::string>("");
    }

    if (node["inference"]) {
        cfg.device = node["inference"]["device"].as<std::string>("cuda");
        cfg.ocr_score_threshold =
            node["inference"]["ocr_score_threshold"].as<float>(cfg.ocr_score_threshold);
        cfg.min_rec_chars =
            node["inference"]["min_rec_chars"].as<int>(cfg.min_rec_chars);
    }

    return cfg;
}

JHDeepCore::TiangangfujianServerConfig FileHelper::loadTiangangfujianConfig(const std::string& config_path)
{
    JHDeepCore::TiangangfujianServerConfig cfg;
    YAML::Node node = YAML::LoadFile(config_path);

    if (node["server"]) {
        cfg.service_name = node["server"]["service_name"].as<std::string>(cfg.service_name);
        cfg.host = node["server"]["host"].as<std::string>(cfg.host);
        cfg.port = node["server"]["port"].as<int>(cfg.port);
    }

    if (node["output"]) {
        cfg.result_dir = node["output"]["result_dir"].as<std::string>(cfg.result_dir);
        cfg.log_dir = node["output"]["log_dir"].as<std::string>(cfg.log_dir);
        cfg.section_crop_dir = node["output"]["section_crop_dir"].as<std::string>("");
        cfg.char_crop_dir = node["output"]["char_crop_dir"].as<std::string>("");
    }

    if (node["models"]) {
        cfg.det_model = node["models"]["det_model"].as<std::string>("");
        cfg.char_seg_model = node["models"]["char_seg_model"].as<std::string>("");
        cfg.direction_cls_model = node["models"]["direction_cls_model"].as<std::string>("");
        cfg.ocr_model = node["models"]["ocr_model"].as<std::string>("");
        cfg.ocr_label = node["models"]["ocr_label"].as<std::string>("");
        cfg.dir_flip_conf_threshold = node["models"]["dir_flip_conf_threshold"].as<float>(0.0f);
        cfg.char_correction = node["models"]["char_correction"].as<bool>(false);
        cfg.char_dedup = node["models"]["char_dedup"].as<bool>(true);
        cfg.prefix_correction = node["models"]["prefix_correction"].as<bool>(true);
    }

    if (node["inference"]) {
        cfg.device = node["inference"]["device"].as<std::string>("cuda");
    }

    // 全局固定检测区域：roi1、roi2… 递增键名连续解析，直到缺失为止（数量不限）。
    // [[x1,y1],[x2,y2]] 两点正矩形 -> x,y,w,h（与 fujian 的 parseRoi 一致）
    if (node["rois"] && node["rois"].IsMap()) {
        const YAML::Node rois_node = node["rois"];
        for (int ri = 1; ; ++ri) {
            std::string key = "roi" + std::to_string(ri);
            if (!rois_node[key]) break;
            const YAML::Node& n = rois_node[key];
            if (!n.IsSequence() || n.size() != 2) break;
            const YAML::Node& p1 = n[0];
            const YAML::Node& p2 = n[1];
            if (!p1.IsSequence() || p1.size() != 2 || !p2.IsSequence() || p2.size() != 2) break;
            int x1 = p1[0].as<int>(), y1 = p1[1].as<int>();
            int x2 = p2[0].as<int>(), y2 = p2[1].as<int>();
            std::array<int, 4> roi = {0, 0, 0, 0};
            roi[0] = std::min(x1, x2);
            roi[1] = std::min(y1, y2);
            roi[2] = std::abs(x2 - x1);
            roi[3] = std::abs(y2 - y1);
            cfg.rois.push_back(roi);
        }
    }

    return cfg;
}

// ocr_tf_wg 任务 ROI 列表解析：roi1、roi2… 递增键名连续解析，直到缺失为止（数量不限）。
// 每个 roi 为顶点序列 [[x1,y1],[x2,y2],...]：2 点 = 两点正矩形（兼容旧格式）；
// >=3 点 = 任意多边形（按顶点顺序闭合）
static std::vector<JHDeepCore::OcrTfWgRoi> parseOcrTfWgRoiList(const YAML::Node& task_node)
{
    std::vector<JHDeepCore::OcrTfWgRoi> rois;
    for (int ri = 1; ; ++ri) {
        std::string key = "roi" + std::to_string(ri);
        if (!task_node[key]) break;
        const YAML::Node& n = task_node[key];
        if (!n.IsSequence() || n.size() < 2) break;
        JHDeepCore::OcrTfWgRoi roi;
        bool ok = true;
        for (const auto& p : n) {
            if (!p.IsSequence() || p.size() != 2) { ok = false; break; }
            roi.points.push_back({p[0].as<int>(), p[1].as<int>()});
        }
        if (!ok || roi.points.size() < 2) break;
        rois.push_back(std::move(roi));
    }
    return rois;
}

JHDeepCore::OcrTfWgServerConfig FileHelper::loadOcrTfWgConfig(const std::string& config_path)
{
    JHDeepCore::OcrTfWgServerConfig cfg;
    YAML::Node node = YAML::LoadFile(config_path);

    if (node["server"]) {
        cfg.service_name = node["server"]["service_name"].as<std::string>(cfg.service_name);
        cfg.host = node["server"]["host"].as<std::string>(cfg.host);
        cfg.port = node["server"]["port"].as<int>(cfg.port);
    }

    if (node["output"]) {
        cfg.result_dir = node["output"]["result_dir"].as<std::string>(cfg.result_dir);
        cfg.log_dir = node["output"]["log_dir"].as<std::string>(cfg.log_dir);
        cfg.ocr_section_crop_dir = node["output"]["ocr_section_crop_dir"].as<std::string>("");
        if (cfg.ocr_section_crop_dir.empty()) {
            // 兼容旧配置键名
            cfg.ocr_section_crop_dir = node["output"]["section_crop_dir"].as<std::string>("");
        }
        cfg.tuofang_section_crop_dir =
            node["output"]["tuofang_section_crop_dir"].as<std::string>("");
        cfg.wangang_section_crop_dir =
            node["output"]["wangang_section_crop_dir"].as<std::string>("");
        cfg.char_crop_dir = node["output"]["char_crop_dir"].as<std::string>("");
    }

    if (node["models"]) {
        cfg.char_seg_model = node["models"]["char_seg_model"].as<std::string>("");
        cfg.direction_cls_model = node["models"]["direction_cls_model"].as<std::string>("");
        cfg.ocr_model = node["models"]["ocr_model"].as<std::string>("");
        cfg.ocr_label = node["models"]["ocr_label"].as<std::string>("");
        cfg.tuofang_model = node["models"]["tuofang_model"].as<std::string>("");
        cfg.tuofang_label = node["models"]["tuofang_label"].as<std::string>("");
        cfg.wangang_model = node["models"]["wangang_model"].as<std::string>("");
        cfg.tuofang_target_class_id = node["models"]["tuofang_target_class_id"].as<int>(1);
        cfg.tuofang_angle_tolerance_deg =
            node["models"]["tuofang_angle_tolerance_deg"].as<float>(8.0f);
        cfg.tuofang_diagonal_diff_tolerance =
            node["models"]["tuofang_diagonal_diff_tolerance"].as<float>(0.05f);
        cfg.dir_flip_conf_threshold = node["models"]["dir_flip_conf_threshold"].as<float>(0.0f);
        cfg.char_correction = node["models"]["char_correction"].as<bool>(false);
        cfg.ocr_flip_retry_conf_threshold =
            node["models"]["ocr_flip_retry_conf_threshold"].as<float>(0.0f);
        cfg.char_dedup = node["models"]["char_dedup"].as<bool>(true);
        cfg.prefix_correction = node["models"]["prefix_correction"].as<bool>(true);
    }

    if (node["inference"]) {
        cfg.device = node["inference"]["device"].as<std::string>("cuda");
    }

    // 检测区域：rois -> 工位(east_detect/west_detect) -> 任务(penma/tuofang/wangang) -> roiN…
    // 工位节点须为映射；任务节点缺失或非映射时跳过，对应任务整图检测
    if (node["rois"] && node["rois"].IsMap()) {
        const YAML::Node rois_node = node["rois"];
        for (const auto& station_kv : rois_node) {
            const YAML::Node& station_node = station_kv.second;
            if (!station_node.IsMap()) continue;
            JHDeepCore::OcrTfWgStationRoi sr;
            sr.station_id = station_kv.first.as<std::string>();
            if (station_node["penma"] && station_node["penma"].IsMap())
                sr.penma.rois = parseOcrTfWgRoiList(station_node["penma"]);
            if (station_node["tuofang"] && station_node["tuofang"].IsMap())
                sr.tuofang.rois = parseOcrTfWgRoiList(station_node["tuofang"]);
            if (station_node["wangang"] && station_node["wangang"].IsMap())
                sr.wangang.rois = parseOcrTfWgRoiList(station_node["wangang"]);
            cfg.station_rois.push_back(std::move(sr));
        }
    }

    return cfg;
}

JHDeepCore::HuaxinServerConfig FileHelper::loadHuaxinConfig(const std::string& config_path)
{
    JHDeepCore::HuaxinServerConfig cfg;
    YAML::Node node = YAML::LoadFile(config_path);

    if (node["server"]) {
        cfg.service_name = node["server"]["service_name"].as<std::string>(cfg.service_name);
        cfg.host = node["server"]["host"].as<std::string>(cfg.host);
        cfg.port = node["server"]["port"].as<int>(cfg.port);
        cfg.url_path = node["server"]["url_path"].as<std::string>(cfg.url_path);
    }

    if (node["output"]) {
        cfg.log_dir = node["output"]["log_dir"].as<std::string>(cfg.log_dir);
    }

    if (node["models"]) {
        cfg.det1_model = node["models"]["det1_model"].as<std::string>("");
        cfg.det2_model = node["models"]["det2_model"].as<std::string>("");
    }

    if (node["inference"]) {
        cfg.device = node["inference"]["device"].as<std::string>("cuda");
    }

    // 有效检测范围（按工位区分）：stations 列表（station_id + points）
    if (node["valid_roi"] && node["valid_roi"]["stations"] && node["valid_roi"]["stations"].IsSequence()) {
        for (const auto& st : node["valid_roi"]["stations"]) {
            JHDeepCore::HuaxinValidRoi vr;
            vr.station_id = st["station_id"].as<std::string>("");
            if (st["points"] && st["points"].IsSequence()) {
                for (const auto& p : st["points"]) {
                    if (p.IsSequence() && p.size() == 2) {
                        vr.points.push_back({p[0].as<int>(), p[1].as<int>()});
                    }
                }
            }
            cfg.valid_rois.push_back(vr);
        }
    }

    if (node["motion"]) {
        cfg.motion_enable = node["motion"]["enable"].as<bool>(cfg.motion_enable);
        cfg.motion_min_move_px = node["motion"]["min_move_px"].as<int>(cfg.motion_min_move_px);
        cfg.motion_reset_timeout_ms = node["motion"]["reset_timeout_ms"].as<int>(cfg.motion_reset_timeout_ms);
        cfg.motion_max_jump_px = node["motion"]["max_jump_px"].as<int>(cfg.motion_max_jump_px);
    }

    return cfg;
}

JHDeepCore::FeigangcaoServerConfig FileHelper::loadFeigangcaoConfig(const std::string& config_path)
{
    JHDeepCore::FeigangcaoServerConfig cfg;
    YAML::Node node = YAML::LoadFile(config_path);

    if (node["server"]) {
        cfg.host = node["server"]["host"].as<std::string>(cfg.host);
        cfg.port = node["server"]["port"].as<int>(cfg.port);
        cfg.url_path = node["server"]["url_path"].as<std::string>(cfg.url_path);
    }

    if (node["output"]) {
        cfg.log_dir = node["output"]["log_dir"].as<std::string>(cfg.log_dir);
        cfg.det_crop_dir = node["output"]["det_crop_dir"].as<std::string>(cfg.det_crop_dir);
        cfg.ocr_crop_dir = node["output"]["ocr_crop_dir"].as<std::string>(cfg.ocr_crop_dir);
        if (cfg.ocr_crop_dir.empty()) {
            // 兼容旧配置键名
            cfg.ocr_crop_dir = node["output"]["cls_crop_dir"].as<std::string>("");
        }
    }

    if (node["models"]) {
        cfg.det_model = node["models"]["det_model"].as<std::string>("");
        cfg.ocr_model = node["models"]["ocr_model"].as<std::string>("");
        cfg.ocr_label = node["models"]["ocr_label"].as<std::string>("");
        if (cfg.ocr_model.empty()) {
            // 兼容旧配置键名
            cfg.ocr_model = node["models"]["cls_model"].as<std::string>("");
        }
        if (cfg.ocr_label.empty()) {
            // 兼容旧配置键名
            cfg.ocr_label = node["models"]["cls_label"].as<std::string>("");
        }
    }

    if (node["inference"]) {
        cfg.device = node["inference"]["device"].as<std::string>("cuda");
        cfg.det_conf_threshold = node["inference"]["det_conf_threshold"].as<float>(cfg.det_conf_threshold);
        cfg.ocr_score_threshold = node["inference"]["ocr_score_threshold"].as<float>(cfg.ocr_score_threshold);
    }

    // 有效检测范围（按工位区分）：stations 列表（station_id + points）
    if (node["valid_roi"] && node["valid_roi"]["stations"] && node["valid_roi"]["stations"].IsSequence()) {
        for (const auto& st : node["valid_roi"]["stations"]) {
            JHDeepCore::FeigangcaoValidRoi vr;
            vr.station_id = st["station_id"].as<std::string>("");
            if (st["points"] && st["points"].IsSequence()) {
                for (const auto& p : st["points"]) {
                    if (p.IsSequence() && p.size() == 2) {
                        vr.points.push_back({p[0].as<int>(), p[1].as<int>()});
                    }
                }
            }
            cfg.valid_rois.push_back(vr);
        }
    }

    return cfg;
}

JHDeepCore::GuokuacheServerConfig FileHelper::loadGuokuacheConfig(const std::string& config_path)
{
    JHDeepCore::GuokuacheServerConfig cfg;
    YAML::Node node = YAML::LoadFile(config_path);

    if (node["server"]) {
        cfg.service_name = node["server"]["service_name"].as<std::string>(cfg.service_name);
        cfg.host = node["server"]["host"].as<std::string>(cfg.host);
        cfg.port = node["server"]["port"].as<int>(cfg.port);
    }

    if (node["output"]) {
        cfg.result_dir = node["output"]["result_dir"].as<std::string>(cfg.result_dir);
        cfg.log_dir = node["output"]["log_dir"].as<std::string>(cfg.log_dir);
        cfg.crop_dir = node["output"]["crop_dir"].as<std::string>(cfg.crop_dir);
    }

    if (node["models"]) {
        cfg.det1_model = node["models"]["det1_model"].as<std::string>("");
        cfg.det2_model = node["models"]["det2_model"].as<std::string>("");
        cfg.ocr_model = node["models"]["ocr_model"].as<std::string>("");
        cfg.ocr_label = node["models"]["ocr_label"].as<std::string>("");
    }

    if (node["inference"]) {
        cfg.device = node["inference"]["device"].as<std::string>("cuda");
    }

    return cfg;
}

JHDeepCore::FujianServerConfig FileHelper::loadFujianConfig(const std::string& config_path)
{
    JHDeepCore::FujianServerConfig cfg;
    YAML::Node node = YAML::LoadFile(config_path);

    if (node["server"]) {
        cfg.service_name = node["server"]["service_name"].as<std::string>(cfg.service_name);
        cfg.host = node["server"]["host"].as<std::string>(cfg.host);
        cfg.port = node["server"]["port"].as<int>(cfg.port);
    }

    if (node["output"]) {
        cfg.result_dir = node["output"]["result_dir"].as<std::string>(cfg.result_dir);
        cfg.log_dir = node["output"]["log_dir"].as<std::string>(cfg.log_dir);
        cfg.roi_crop_dir = node["output"]["roi_crop_dir"].as<std::string>(cfg.roi_crop_dir);
        cfg.char_crop_dir = node["output"]["char_crop_dir"].as<std::string>(cfg.char_crop_dir);
    }

    if (node["inference"]) {
        cfg.device = node["inference"]["device"].as<std::string>("cuda");
    }

    // 解析 [[x1,y1],[x2,y2]] 两点正矩形 -> x,y,w,h
    auto parseRoi = [](const YAML::Node& n, std::array<int, 4>& out) {
        if (!n || !n.IsSequence() || n.size() != 2) return;
        YAML::Node p1 = n[0];
        YAML::Node p2 = n[1];
        if (!p1.IsSequence() || p1.size() != 2 || !p2.IsSequence() || p2.size() != 2) return;
        int x1 = p1[0].as<int>(), y1 = p1[1].as<int>();
        int x2 = p2[0].as<int>(), y2 = p2[1].as<int>();
        out[0] = std::min(x1, x2);
        out[1] = std::min(y1, y2);
        out[2] = std::abs(x2 - x1);
        out[3] = std::abs(y2 - y1);
    };

    if (node["stations"] && node["stations"].IsSequence()) {
        for (const auto& st : node["stations"]) {
            JHDeepCore::FujianStationConfig sc;
            sc.station_id = st["station_id"].as<int>(0);
            sc.det_model_path = st["det_model_path"].as<std::string>("");
            sc.rec_model_path = st["rec_model_path"].as<std::string>("");
            sc.rec_label_path = st["rec_label_path"].as<std::string>("");
            // roi1、roi2… 递增键名连续解析，直到缺失为止（数量不限）
            for (int ri = 1; ; ++ri) {
                std::string key = "roi" + std::to_string(ri);
                if (!st[key]) break;
                std::array<int, 4> roi = {0, 0, 0, 0};
                parseRoi(st[key], roi);
                sc.rois.push_back(roi);
            }
            cfg.stations.push_back(sc);
        }
    }

    return cfg;
}

JHDeepCore::TedaiJuanquServerConfig FileHelper::loadTedaiJuanquConfig(const std::string& config_path)
{
    JHDeepCore::TedaiJuanquServerConfig cfg;
    YAML::Node node = YAML::LoadFile(config_path);

    if (node["server"]) {
        cfg.service_name = node["server"]["service_name"].as<std::string>(cfg.service_name);
        cfg.host = node["server"]["host"].as<std::string>(cfg.host);
        cfg.port = node["server"]["port"].as<int>(cfg.port);
        cfg.url_path = node["server"]["url_path"].as<std::string>(cfg.url_path);
    }

    if (node["output"]) {
        cfg.result_dir = node["output"]["result_dir"].as<std::string>(cfg.result_dir);
        cfg.log_dir = node["output"]["log_dir"].as<std::string>(cfg.log_dir);
    }

    if (node["inference"]) {
        cfg.device = node["inference"]["device"].as<std::string>("cuda");
        cfg.liuzhi_roi_file = node["inference"]["liuzhi_roi_file"].as<std::string>(cfg.liuzhi_roi_file);
        cfg.classify_model = node["inference"]["classify_model"].as<std::string>("");
        cfg.enable_classify = node["inference"]["enable_classify"].as<bool>(false);
        cfg.debug_log_enable = node["inference"]["debug_log_enable"].as<bool>(false);
    }

    if (node["cameras"] && node["cameras"].IsSequence()) {
        for (const auto& cam : node["cameras"]) {
            JHDeepCore::TedaiJuanquCameraConfig cc;
            cc.camera_id = cam["camera_id"].as<int>(0);
            cc.det_model = cam["det_model"].as<std::string>("");
            cc.entry_radius_px = cam["entry_radius_px"].as<int>(-1);
            cc.entry_mode = cam["entry_mode"].as<std::string>("");
            cfg.cameras.push_back(cc);
        }
    }

    if (node["events"]) {
        const YAML::Node& ev = node["events"];
        cfg.events.enable = ev["enable"].as<bool>(cfg.events.enable);
        cfg.events.draw_debug = ev["draw_debug"].as<bool>(cfg.events.draw_debug);
        cfg.events.entry_radius_px = ev["entry_radius_px"].as<int>(cfg.events.entry_radius_px);
        cfg.events.entry_mode = ev["entry_mode"].as<std::string>(cfg.events.entry_mode);
        cfg.events.dedup_frames = ev["dedup_frames"].as<int>(cfg.events.dedup_frames);
        cfg.events.track_timeout_ms =
            ev["track_timeout_ms"].as<int>(cfg.events.track_timeout_ms);
        cfg.events.match_radius_px =
            ev["match_radius_px"].as<int>(cfg.events.match_radius_px);
        cfg.events.max_missed = ev["max_missed"].as<int>(cfg.events.max_missed);
    }

    if (node["motion"]) {
        const auto &m = node["motion"];
        cfg.motion.draw = m["draw"].as<bool>(cfg.motion.draw);
        cfg.motion.jitter_px = m["jitter_px"].as<int>(cfg.motion.jitter_px);
        cfg.motion.move_px = m["move_px"].as<int>(cfg.motion.move_px);
        cfg.motion.confirm_samples = m["confirm_samples"].as<int>(cfg.motion.confirm_samples);
        cfg.motion.stop_ms = m["stop_ms"].as<int>(cfg.motion.stop_ms);
        cfg.motion.timeout_ms = m["timeout_ms"].as<int>(cfg.motion.timeout_ms);
        cfg.motion.match_radius_px = m["match_radius_px"].as<int>(cfg.motion.match_radius_px);
        cfg.motion.max_missed = m["max_missed"].as<int>(cfg.motion.max_missed);
    }

    return cfg;
}

JHDeepCore::ZbsltjServerConfig FileHelper::loadZbsltjConfig(const std::string& config_path)
{
    JHDeepCore::ZbsltjServerConfig cfg;
    YAML::Node node = YAML::LoadFile(config_path);

    if (node["server"]) {
        cfg.service_name = node["server"]["service_name"].as<std::string>(cfg.service_name);
        cfg.host = node["server"]["host"].as<std::string>(cfg.host);
        cfg.port = node["server"]["port"].as<int>(cfg.port);
    }

    if (node["output"]) {
        cfg.result_dir = node["output"]["result_dir"].as<std::string>(cfg.result_dir);
        cfg.log_dir = node["output"]["log_dir"].as<std::string>(cfg.log_dir);
    }

    if (node["models"]) {
        cfg.billet_det_model = node["models"]["billet_det_model"].as<std::string>("");
        cfg.char_seg_model = node["models"]["char_seg_model"].as<std::string>("");
        cfg.ocr_model = node["models"]["ocr_model"].as<std::string>("");
        cfg.ocr_label = node["models"]["ocr_label"].as<std::string>("");
    }

    if (node["inference"]) {
        cfg.device = node["inference"]["device"].as<std::string>("cuda");
    }

    return cfg;
}

JHDeepCore::GxJingzhengServerConfig FileHelper::loadGxJingzhengConfig(const std::string& config_path)
{
    JHDeepCore::GxJingzhengServerConfig cfg;
    YAML::Node node = YAML::LoadFile(config_path);

    if (node["server"]) {
        cfg.service_name = node["server"]["service_name"].as<std::string>(cfg.service_name);
        cfg.host = node["server"]["host"].as<std::string>(cfg.host);
        cfg.port = node["server"]["port"].as<int>(cfg.port);
    }

    if (node["output"]) {
        cfg.result_dir = node["output"]["result_dir"].as<std::string>(cfg.result_dir);
        cfg.split_dir = node["output"]["split_dir"].as<std::string>(cfg.split_dir);
        cfg.log_dir = node["output"]["log_dir"].as<std::string>(cfg.log_dir);
        cfg.char_crop_dir = node["output"]["char_crop_dir"].as<std::string>(cfg.char_crop_dir);
    }

    if (node["models"]) {
        cfg.dingwei_model = node["models"]["dingwei_model"].as<std::string>("");
        cfg.dingwei_label = node["models"]["dingwei_label"].as<std::string>("");
        cfg.seg_model = node["models"]["seg_model"].as<std::string>("");
        cfg.seg_label = node["models"]["seg_label"].as<std::string>("");
        cfg.direction_cls_model = node["models"]["direction_cls_model"].as<std::string>("");
        cfg.ocr_model = node["models"]["ocr_model"].as<std::string>("");
        cfg.ocr_label = node["models"]["ocr_label"].as<std::string>("");
        cfg.tiebiao_config = node["models"]["tiebiao_config"].as<std::string>("");
    }

    if (node["classes"]) {
        cfg.zifu_class_name = node["classes"]["zifu_class_name"].as<std::string>(cfg.zifu_class_name);
        cfg.gangbiao_class_name = node["classes"]["gangbiao_class_name"].as<std::string>(cfg.gangbiao_class_name);
    }

    if (node["inference"]) {
        cfg.device = node["inference"]["device"].as<std::string>("cuda");
    }

    return cfg;
}

std::vector<std::string> FileHelper::splitStringByCsharp(const std::string& str)
{
    std::vector<std::string> tokens;
    std::istringstream iss(str);
    std::string token;
    while (std::getline(iss, token, '#')) {
        tokens.push_back(token);
    }
    return tokens;
}

bool FileHelper::ensureDirectoryExists(const std::string& path)
{
#ifdef _WIN32
    if (_access(path.c_str(), 0) != 0) {
        if (_mkdir(path.c_str()) != 0) {
            std::string parent = path;
            size_t pos = parent.find_last_of("\\/");
            if (pos != std::string::npos) {
                ensureDirectoryExists(parent.substr(0, pos));
            }
            _mkdir(path.c_str());
        }
    }
#else
    if (access(path.c_str(), F_OK) != 0) {
        if (mkdir(path.c_str(), 0755) != 0) {
            std::string parent = path;
            size_t pos = parent.find_last_of("\\/");
            if (pos != std::string::npos) {
                ensureDirectoryExists(parent.substr(0, pos));
            }
            mkdir(path.c_str(), 0755);
        }
    }
#endif
    return true;
}

void FileHelper::writeLog(std::ofstream& fout, const std::string& msg)
{
#ifdef _WIN32
    SYSTEMTIME sys;
    GetLocalTime(&sys);
    fout << msg << std::endl;
    fout << "timestamp[" << sys.wYear << std::setfill('0') << std::setw(2) << sys.wMonth
         << std::setfill('0') << std::setw(2) << sys.wDay
         << std::setfill('0') << std::setw(2) << sys.wHour
         << std::setfill('0') << std::setw(2) << sys.wMinute
         << std::setfill('0') << std::setw(2) << sys.wSecond << "]" << std::endl;
#else
    time_t now = time(nullptr);
    char timestamp[20];
    strftime(timestamp, sizeof(timestamp), "%Y%m%d%H%M%S", localtime(&now));
    fout << msg << std::endl;
    fout << "timestamp[" << timestamp << "]" << std::endl;
#endif
}

void FileHelper::createSplitDirectories(const std::string& split_dir, int station_id, const tm* t)
{
    std::string base = cv::format("%s\\station_%02d\\%d%02d%02d",
        split_dir.c_str(), station_id,
        t->tm_year + 1900, t->tm_mon + 1, t->tm_mday);
    ensureDirectoryExists(base);

    const char* subdirs[] = {"biaoqian\\ok", "biaoqian\\ng",
                             "gangyin\\ok", "gangyin\\ng",
                             "penma\\ok", "penma\\ng"};
    for (auto s : subdirs) {
        ensureDirectoryExists(base + "\\" + s);
    }
}
