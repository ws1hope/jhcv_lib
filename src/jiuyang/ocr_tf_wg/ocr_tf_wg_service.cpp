#include "JHDeepCore.h"
#include "ocr_tf_wg_pipeline.h"
#include "file_utils.h"
#include "json.hpp"

#include <chrono>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <iostream>
#include <mutex>
#include <sstream>

#include <opencv2/imgcodecs.hpp>

using json = nlohmann::json;

namespace JHDeepCore {

// picture_path 按英文字符 '&' 拆分为多段（顺序：喷号、脱方、弯钢相机图），
// 去除两端空白，空 token 丢弃。请求 JSON 解析失败时返回空 vector。
static std::vector<std::string> splitPicturePaths(const std::string& picture_path)
{
    std::vector<std::string> out;
    std::istringstream iss(picture_path);
    std::string token;
    while (std::getline(iss, token, '&')) {
        size_t b = token.find_first_not_of(" \t\r\n");
        if (b == std::string::npos) continue;
        size_t e = token.find_last_not_of(" \t\r\n");
        out.push_back(token.substr(b, e - b + 1));
    }
    return out;
}

class OcrTfWgServicePrivate {
public:
    explicit OcrTfWgServicePrivate(const std::string& config_path)
        : config_(FileHelper::loadOcrTfWgConfig(config_path))
    {
        pipeline_ = std::make_unique<Pipeline::OcrTfWgPipeline>(config_);
    }

    const OcrTfWgServerConfig& config() const { return config_; }

    std::string handleRequest(const std::string& req_body)
    {
        std::lock_guard<std::mutex> lock(mtx_);
        auto start_time = std::chrono::high_resolution_clock::now();

        time_t currentTime = time(NULL);
        char chCurrentTime[256];
        strftime(chCurrentTime, sizeof(chCurrentTime), "%Y%m%d", localtime(&currentTime));
        std::string filename = std::string(chCurrentTime) + "@OcrTfWg.txt";
        std::string fileFullName = config_.log_dir + "\\" + filename;
        FileHelper::ensureDirectoryExists(config_.log_dir);
        std::ofstream fout;
        fout.open(fileFullName.c_str(), std::ios::app);

        std::string station_id;
        std::string picture_path;

        try {
            json req_json = json::parse(req_body);
            if (req_json.contains("station_id")) {
                const auto& v = req_json["station_id"];
                if (v.is_string()) {
                    station_id = v.get<std::string>();
                } else if (v.is_number_integer()) {
                    station_id = std::to_string(v.get<int>());
                }
            }
            if (req_json.contains("picture_path")) {
                const auto& v = req_json["picture_path"];
                if (v.is_string()) {
                    picture_path = v.get<std::string>();
                }
            }
        } catch (...) {
            fout << "Failed to parse request body" << std::endl;
        }

        // 仅 east_detect / west_detect 两个工位编号，其余原样返回并告警
        // （未知工位无匹配 ROI，喷号按整图检测）
        if (!station_id.empty() && station_id != "east_detect"
                && station_id != "west_detect") {
            fout << "warning: unknown station_id: " << station_id << std::endl;
        }

        fout << "recv station:" << station_id
             << " path:" << picture_path << std::endl;

        // 按 '&' 拆分 3 个相机图路径：0=喷号 1=脱方 2=弯钢，缺段视为空
        std::vector<std::string> paths = splitPicturePaths(picture_path);
        std::string penma_path = paths.size() > 0 ? paths[0] : "";
        std::string tuofang_path = paths.size() > 1 ? paths[1] : "";
        std::string wangang_path = paths.size() > 2 ? paths[2] : "";
        fout << "infer penma:" << penma_path
             << " tuofang:" << tuofang_path
             << " wangang:" << wangang_path << std::endl;

        json root;
        root["station_id"] = station_id;
        root["ocr"] = buildOcrResult(penma_path, station_id, false, fout, "");
        // 脱方：配置 tuofang_model 后返回 YES/NO/NG 真实结果，否则 NA 占位；
        // 弯钢：按工位旋转 + ROI 裁剪预处理（检测未接入，恒返回 NA，结果图为
        // 旋转后 ROI 标注图），均无 result 字段
        root["tuofang"] = buildTuofangResult(tuofang_path, station_id, false, fout, "");
        root["wangang"] = buildWangangResult(wangang_path, station_id, false, fout, "");

        auto end_time = std::chrono::high_resolution_clock::now();
        double total_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            end_time - start_time).count();
        root["time_cost"] = std::round(total_ms * 100.0) / 100.0;

        std::cout << "[RESULT] " << root.dump() << std::endl;
        fout.close();

        return root.dump();
    }

    int runLocalTest(const std::string& image_path,
                     const std::string& station_id,
                     const std::string& out_dir,
                     const std::string& task)
    {
        // 本地测试结果输出目录：未指定时用当前目录下的 ocr_tf_wg_result/
        std::string local_out_dir = out_dir.empty() ? "ocr_tf_wg_result" : out_dir;
        FileHelper::ensureDirectoryExists(local_out_dir);

        std::cout << "=== Local Test Mode ===" << std::endl;
        std::cout << "  image:   " << image_path << std::endl;
        std::cout << "  station: " << station_id << std::endl;
        std::cout << "  task:    " << task << std::endl;
        std::cout << "  device:  " << config_.device << std::endl;
        std::cout << "  out_dir: " << local_out_dir << std::endl;
        std::cout << std::endl;

        std::ofstream fout;  // 本地测试不写日志

        auto start_time = std::chrono::high_resolution_clock::now();
        json root;
        root["station_id"] = station_id;
        bool tuofang_task = (task == "tuofang");
        bool wangang_task = (task == "wangang");
        root["ocr"] = buildNaResult("");
        root["tuofang"] = buildNaResult("");
        root["wangang"] = buildNaResult("");
        if (tuofang_task) {
            // 脱方任务：输入图作为脱方相机图处理
            root["tuofang"] = buildTuofangResult(image_path, station_id, true,
                                                 fout, local_out_dir);
        } else if (wangang_task) {
            // 弯钢任务：输入图作为弯钢相机图处理（按工位旋转 + ROI 裁剪，检测未接入）
            root["wangang"] = buildWangangResult(image_path, station_id, true,
                                                 fout, local_out_dir);
        } else {
            root["ocr"] = buildOcrResult(image_path, station_id, true, fout, local_out_dir);
        }
        auto end_time = std::chrono::high_resolution_clock::now();
        double total_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            end_time - start_time).count();
        root["time_cost"] = std::round(total_ms * 100.0) / 100.0;

        std::cout << std::endl;
        std::cout << "=== Result ===" << std::endl;
        std::cout << root.dump(2) << std::endl;
        std::cout << "total time: " << total_ms << " ms" << std::endl;

        // 本地测试当前任务节点异常时返回 1，便于批量测试汇总：
        //   ocr     - state_flag != OK（读图失败或 OCR 无结果）
        //   tuofang - YES/NO 均为推理成功；NG（读图失败/无分割结果）或 NA（未配置模型）
        //   wangang - 结果图生成成功（旋转 + ROI 标注）返回 0，读图失败返回 1
        if (tuofang_task) {
            const std::string flag = root["tuofang"].value("state_flag", "NG");
            return (flag == "YES" || flag == "NO") ? 0 : 1;
        }
        if (wangang_task) {
            const std::string pic = root["wangang"].value("picture_path", "");
            return (pic.empty() || pic == image_path) ? 1 : 0;
        }
        return root["ocr"].value("state_flag", "NG") == "OK" ? 0 : 1;
    }

private:
    // 任务占位结果（弯钢模型未上线；脱方未配置 tuofang_model 时亦复用）：
    //   state_flag   - 恒 "NA"，不作为异常告警依据
    //   source_path  - 该位置请求的图片路径（缺失时为 ""）
    //   picture_path - 恒 ""（无结果图）
    // 注意：无 result 字段；弯钢上线后结果图按
    // result_dir\wangang\<工位>\<日期>\<时间戳>_<毫秒>_wangang.jpg 保存（同 penma/tuofang 规则），
    // ROI 裁剪图用 config 的 wangang_section_crop_dir 保存
    json buildNaResult(const std::string& picture_path)
    {
        json item;
        item["state_flag"] = "NA";
        item["source_path"] = picture_path;
        item["picture_path"] = "";
        return item;
    }

    // 喷号 OCR 单图处理，返回 ocr 任务节点：
    //   state_flag   - OK（识别成功）/ NG（路径为空、读图失败或 OCR 无结果）
    //   result       - 各断面 OCR 文本按 x 从左到右逗号拼接；NG 时为 ""
    //   source_path  - 请求的图片路径
    //   picture_path - 标注结果图路径；NG 时回填请求原路径
    json buildOcrResult(const std::string& picture_path,
                        const std::string& station_id,
                        bool verbose,
                        std::ofstream& fout,
                        const std::string& out_dir)
    {
        json item;

        // NG：result 置空，picture_path 回填请求原路径
        auto ngResult = [&]() {
            item["state_flag"] = "NG";
            item["result"] = "";
            item["source_path"] = picture_path;
            item["picture_path"] = picture_path;
            return item;
        };

        if (picture_path.empty()) {
            fout << "penma image path empty" << std::endl;
            return ngResult();
        }

        cv::Mat src_img = cv::imread(picture_path);
        if (!src_img.data) {
            fout << "detect failed! empty image: " << picture_path << std::endl;
            return ngResult();
        }

        Pipeline::OcrTfWgPipelineResult pr = pipeline_->process(station_id, src_img, verbose);

        // 结果图保存路径：本地测试用 out_dir，服务端按任务分目录
        // result_dir\penma\<station>\<日期>\，文件名含毫秒避免同秒互相覆盖
        std::string save_path;
        std::string stem;
        if (verbose) {
            stem = std::filesystem::path(picture_path).stem().string();
            if (stem.empty()) stem = "result";
            save_path = out_dir + "/" + stem + "_penma.jpg";
        } else {
            time_t currtime = time(NULL);
            tm* t = localtime(&currtime);
            auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count() % 1000;
            std::string folderPath = cv::format("%s\\penma\\%s\\%04d%02d%02d",
                config_.result_dir.c_str(), station_id.c_str(),
                t->tm_year + 1900, t->tm_mon + 1, t->tm_mday);
            FileHelper::ensureDirectoryExists(folderPath);

            save_path = cv::format(
                "%s\\%04d%02d%02d%02d%02d%02d_%03d_penma.jpg",
                folderPath.c_str(),
                t->tm_year + 1900, t->tm_mon + 1, t->tm_mday,
                t->tm_hour, t->tm_min, t->tm_sec, (int)now_ms);
        }

        if (!pr.annotated_image.empty()) {
            cv::imwrite(save_path, pr.annotated_image);
        } else {
            cv::imwrite(save_path, src_img);
        }
        if (verbose) {
            std::cout << "[INFO] Annotated image saved: " << save_path << std::endl;
        }

        // 保存断面(ROI)裁剪图（ocr_section_crop_dir 为空则不保存）
        if (!config_.ocr_section_crop_dir.empty() && !pr.sections.empty()) {
            std::string sec_folder = verbose ? out_dir
                : folderForCrops(config_.ocr_section_crop_dir, station_id);
            std::string sec_ts = timeStampForCrops();
            if (!verbose) {
                FileHelper::ensureDirectoryExists(sec_folder);
            }
            for (int i = 0; i < (int)pr.sections.size(); i++) {
                if (pr.sections[i].section_image.empty()) continue;
                std::string crop_path;
                if (verbose) {
                    crop_path = cv::format("%s/%s_sec_%02d.jpg",
                        out_dir.c_str(), stem.c_str(), i + 1);
                } else {
                    crop_path = cv::format("%s\\%s_sec_%02d.jpg",
                        sec_folder.c_str(), sec_ts.c_str(), i + 1);
                }
                cv::imwrite(crop_path, pr.sections[i].section_image);
                if (verbose) {
                    std::cout << "[INFO] Section crop saved: " << crop_path << std::endl;
                } else {
                    fout << "section crop saved: " << crop_path << std::endl;
                }
            }
        }

        // 保存方向矫正后字符裁剪图（char_crop_dir 为空则不保存）
        if (!config_.char_crop_dir.empty()) {
            std::string char_folder = verbose ? out_dir
                : folderForCrops(config_.char_crop_dir, station_id);
            std::string char_ts = timeStampForCrops();
            if (!verbose) {
                FileHelper::ensureDirectoryExists(char_folder);
            }
            for (int i = 0; i < (int)pr.sections.size(); i++) {
                for (int ci = 0; ci < (int)pr.sections[i].chars.size(); ci++) {
                    const auto& chr = pr.sections[i].chars[ci];
                    if (chr.image_after_flip.empty()) continue;
                    std::string crop_path;
                    if (verbose) {
                        crop_path = cv::format("%s/%s_sec_%02d_char_%02d.jpg",
                            out_dir.c_str(), stem.c_str(), i + 1, ci + 1);
                    } else {
                        crop_path = cv::format("%s\\%s_sec_%02d_char_%02d.jpg",
                            char_folder.c_str(), char_ts.c_str(), i + 1, ci + 1);
                    }
                    cv::imwrite(crop_path, chr.image_after_flip);
                    if (verbose) {
                        std::cout << "[INFO] Char crop saved: " << crop_path << std::endl;
                    } else {
                        fout << "char crop saved: " << crop_path << std::endl;
                    }
                }
            }
        }

        item["state_flag"] = pr.all_results.empty() ? "NG" : "OK";
        item["result"] = pr.all_results;
        item["source_path"] = picture_path;
        item["picture_path"] = save_path;

        return item;
    }

    // 脱方检测单图处理，返回 tuofang 任务节点（tuofang_model 未配置时走 NA 占位）：
    //   state_flag   - YES（检出脱方：存在内角偏离 90° 超容差的实例）
    //                  / NO（断面直角全部正常）
    //                  / NG（路径为空、读图失败或分割无结果）
    //                  / NA（未配置脱方模型，走 buildNaResult）
    //   source_path  - 请求的图片路径
    //   picture_path - 标注结果图路径（四边形+角度标注）；NG 时回填请求原路径
    // 注意：与 NA 占位一致，不带 result 字段，检出与否由 state_flag 表达
    json buildTuofangResult(const std::string& picture_path,
                            const std::string& station_id,
                            bool verbose,
                            std::ofstream& fout,
                            const std::string& out_dir)
    {
        // 未配置脱方模型：维持 NA 占位（不作为异常告警依据）
        if (!pipeline_->tuofangEnabled()) {
            return buildNaResult(picture_path);
        }

        json item;

        // NG：无结果图，picture_path 回填请求原路径
        auto ngResult = [&]() {
            item["state_flag"] = "NG";
            item["source_path"] = picture_path;
            item["picture_path"] = picture_path;
            return item;
        };

        if (picture_path.empty()) {
            fout << "tuofang image path empty" << std::endl;
            return ngResult();
        }

        cv::Mat src_img = cv::imread(picture_path);
        if (!src_img.data) {
            fout << "tuofang detect failed! empty image: " << picture_path << std::endl;
            return ngResult();
        }

        Pipeline::OcrTfWgTuofangResult tr =
            pipeline_->processTuofang(station_id, src_img, verbose);
        if (tr.items.empty()) {
            fout << "tuofang no section instance detected: " << picture_path << std::endl;
            return ngResult();
        }

        // 结果图保存路径：本地测试用 out_dir，服务端按任务分目录
        // result_dir\tuofang\<station>\<日期>\，文件名含毫秒避免同秒互相覆盖
        std::string save_path;
        std::string stem;
        if (verbose) {
            stem = std::filesystem::path(picture_path).stem().string();
            if (stem.empty()) stem = "result";
            save_path = out_dir + "/" + stem + "_tuofang.jpg";
        } else {
            time_t currtime = time(NULL);
            tm* t = localtime(&currtime);
            auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count() % 1000;
            std::string folderPath = cv::format("%s\\tuofang\\%s\\%04d%02d%02d",
                config_.result_dir.c_str(), station_id.c_str(),
                t->tm_year + 1900, t->tm_mon + 1, t->tm_mday);
            FileHelper::ensureDirectoryExists(folderPath);

            save_path = cv::format(
                "%s\\%04d%02d%02d%02d%02d%02d_%03d_tuofang.jpg",
                folderPath.c_str(),
                t->tm_year + 1900, t->tm_mon + 1, t->tm_mday,
                t->tm_hour, t->tm_min, t->tm_sec, (int)now_ms);
        }

        if (!tr.annotated_image.empty()) {
            cv::imwrite(save_path, tr.annotated_image);
        } else {
            cv::imwrite(save_path, src_img);
        }
        if (verbose) {
            std::cout << "[INFO] Tuofang annotated image saved: " << save_path << std::endl;
        }
        fout << "tuofang annotated image saved: " << save_path << std::endl;

        // 保存脱方 ROI 裁剪图（tuofang_section_crop_dir 为空则不保存）
        if (!config_.tuofang_section_crop_dir.empty() && !tr.section_crops.empty()) {
            std::string sec_folder = verbose ? out_dir
                : folderForCrops(config_.tuofang_section_crop_dir, station_id);
            std::string sec_ts = timeStampForCrops();
            if (!verbose) {
                FileHelper::ensureDirectoryExists(sec_folder);
            }
            for (int i = 0; i < (int)tr.section_crops.size(); i++) {
                if (tr.section_crops[i].empty()) continue;
                std::string crop_path;
                if (verbose) {
                    crop_path = cv::format("%s/%s_tuofang_sec_%02d.jpg",
                        out_dir.c_str(), stem.c_str(), i + 1);
                } else {
                    crop_path = cv::format("%s\\%s_tuofang_sec_%02d.jpg",
                        sec_folder.c_str(), sec_ts.c_str(), i + 1);
                }
                cv::imwrite(crop_path, tr.section_crops[i]);
                if (verbose) {
                    std::cout << "[INFO] Tuofang section crop saved: " << crop_path << std::endl;
                } else {
                    fout << "tuofang section crop saved: " << crop_path << std::endl;
                }
            }
        }

        bool has_alert = false;
        for (const auto& it : tr.items) {
            if (it.has_alert) {
                has_alert = true;
                break;
            }
        }

        item["state_flag"] = has_alert ? "YES" : "NO";
        item["source_path"] = picture_path;
        item["picture_path"] = save_path;

        return item;
    }

    // 弯钢任务单图处理（检测算法未接入，当前仅预处理）：
    //   ① 按工位旋转：east_detect 左转 90°（逆时针）/ west_detect 右转 90°（顺时针），
    //      其余工位不旋转
    //   ② 按旋转后图像坐标配置的 wangang ROI 逐区域裁剪（支持多边形，多边形外像素置黑），
    //      存 wangang_section_crop_dir（为空则不保存）
    //   state_flag   - 恒 "NA"（检测未上线），不作为异常告警依据
    //   source_path  - 请求的图片路径
    //   picture_path - 旋转后 ROI 标注结果图路径；路径为空/读图失败时回填请求原路径
    json buildWangangResult(const std::string& picture_path,
                            const std::string& station_id,
                            bool verbose,
                            std::ofstream& fout,
                            const std::string& out_dir)
    {
        json item;
        auto naResult = [&]() {
            item["state_flag"] = "NA";
            item["source_path"] = picture_path;
            item["picture_path"] = picture_path;
            return item;
        };

        if (picture_path.empty()) {
            fout << "wangang image path empty" << std::endl;
            return naResult();
        }

        cv::Mat src_img = cv::imread(picture_path);
        if (!src_img.data) {
            fout << "wangang empty image: " << picture_path << std::endl;
            return naResult();
        }

        Pipeline::OcrTfWgWangangResult wr =
            pipeline_->processWangang(station_id, src_img, verbose);

        // 结果图保存路径：本地测试用 out_dir，服务端按任务分目录
        // result_dir\wangang\<station>\<日期>\ 下，文件名含毫秒避免同秒互相覆盖
        std::string save_path;
        std::string stem;
        if (verbose) {
            stem = std::filesystem::path(picture_path).stem().string();
            if (stem.empty()) stem = "result";
            save_path = out_dir + "/" + stem + "_wangang.jpg";
        } else {
            time_t currtime = time(NULL);
            tm* t = localtime(&currtime);
            auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count() % 1000;
            std::string folderPath = cv::format("%s\\wangang\\%s\\%04d%02d%02d",
                config_.result_dir.c_str(), station_id.c_str(),
                t->tm_year + 1900, t->tm_mon + 1, t->tm_mday);
            FileHelper::ensureDirectoryExists(folderPath);

            save_path = cv::format(
                "%s\\%04d%02d%02d%02d%02d%02d_%03d_wangang.jpg",
                folderPath.c_str(),
                t->tm_year + 1900, t->tm_mon + 1, t->tm_mday,
                t->tm_hour, t->tm_min, t->tm_sec, (int)now_ms);
        }

        if (!wr.annotated_image.empty()) {
            cv::imwrite(save_path, wr.annotated_image);
        } else {
            cv::imwrite(save_path, src_img);
        }
        if (verbose) {
            std::cout << "[INFO] Wangang annotated image saved: " << save_path << std::endl;
        }
        fout << "wangang annotated image saved: " << save_path << std::endl;

        // 保存弯钢 ROI 裁剪图（wangang_section_crop_dir 为空则不保存）
        if (!config_.wangang_section_crop_dir.empty() && !wr.section_crops.empty()) {
            std::string sec_folder = verbose ? out_dir
                : folderForCrops(config_.wangang_section_crop_dir, station_id);
            std::string sec_ts = timeStampForCrops();
            if (!verbose) {
                FileHelper::ensureDirectoryExists(sec_folder);
            }
            for (int i = 0; i < (int)wr.section_crops.size(); i++) {
                if (wr.section_crops[i].empty()) continue;
                std::string crop_path;
                if (verbose) {
                    crop_path = cv::format("%s/%s_wangang_sec_%02d.jpg",
                        out_dir.c_str(), stem.c_str(), i + 1);
                } else {
                    crop_path = cv::format("%s\\%s_wangang_sec_%02d.jpg",
                        sec_folder.c_str(), sec_ts.c_str(), i + 1);
                }
                cv::imwrite(crop_path, wr.section_crops[i]);
                if (verbose) {
                    std::cout << "[INFO] Wangang section crop saved: " << crop_path << std::endl;
                } else {
                    fout << "wangang section crop saved: " << crop_path << std::endl;
                }
            }
        }

        item["state_flag"] = "NA";
        item["source_path"] = picture_path;
        item["picture_path"] = save_path;

        return item;
    }

    // 裁剪图保存目录：\<crop_dir>\<station>\<YYYYMMDD>，与结果图目录结构一致
    static std::string folderForCrops(const std::string& crop_dir,
                                      const std::string& station_id)
    {
        time_t currtime = time(NULL);
        tm* t = localtime(&currtime);
        return cv::format("%s\\%s\\%04d%02d%02d", crop_dir.c_str(), station_id.c_str(),
                          t->tm_year + 1900, t->tm_mon + 1, t->tm_mday);
    }

    // 裁剪图文件名时间戳（含毫秒），同一请求内各断面共享同一前缀
    static std::string timeStampForCrops()
    {
        time_t currtime = time(NULL);
        tm* t = localtime(&currtime);
        auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count() % 1000;
        return cv::format("%04d%02d%02d%02d%02d%02d_%03d",
                          t->tm_year + 1900, t->tm_mon + 1, t->tm_mday,
                          t->tm_hour, t->tm_min, t->tm_sec, (int)now_ms);
    }

    OcrTfWgServerConfig config_;
    std::unique_ptr<Pipeline::OcrTfWgPipeline> pipeline_;
    std::mutex mtx_;
};

OcrTfWgService::OcrTfWgService(const std::string& config_path)
    : m_pHandle(std::make_shared<OcrTfWgServicePrivate>(config_path))
{
}

OcrTfWgService::~OcrTfWgService() = default;

const OcrTfWgServerConfig& OcrTfWgService::config() const
{
    return m_pHandle->config();
}

std::string OcrTfWgService::handleRequest(const std::string& req_body)
{
    return m_pHandle->handleRequest(req_body);
}

int OcrTfWgService::runLocalTest(const std::string& image_path,
                                 const std::string& station_id,
                                 const std::string& out_dir,
                                 const std::string& task)
{
    return m_pHandle->runLocalTest(image_path, station_id, out_dir, task);
}

} // namespace JHDeepCore
