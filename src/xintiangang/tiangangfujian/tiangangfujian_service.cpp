#include "JHDeepCore.h"
#include "tiangangfujian_pipeline.h"
#include "file_utils.h"
#include "json.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <ctime>
#include <filesystem>
#include <iostream>
#include <mutex>

#include <opencv2/imgcodecs.hpp>

using json = nlohmann::json;

namespace JHDeepCore {

// 路径展开：'#' 分隔多个路径，每个 token 若为目录则收集其中图片文件
// （按扩展名过滤、文件名排序，不递归子目录），为文件时原样保留。
// 不存在的路径原样保留，由 imread 失败走 NG 分支。HTTP 入口对非法路径
// 使用 error_code 重载，避免抛异常。
static std::vector<std::string> expandPicturePaths(const std::string& picture_path)
{
    static const char* kImageExts[] = {
        ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"
    };

    std::vector<std::string> out;
    for (const std::string& tok : FileHelper::splitStringByCsharp(picture_path)) {
        if (tok.empty()) continue;

        std::error_code ec;
        if (std::filesystem::is_directory(tok, ec)) {
            std::vector<std::string> dir_images;
            for (const auto& entry : std::filesystem::directory_iterator(tok, ec)) {
                if (!entry.is_regular_file(ec)) continue;
                std::string ext = entry.path().extension().string();
                std::transform(ext.begin(), ext.end(), ext.begin(),
                               [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                for (const char* image_ext : kImageExts) {
                    if (ext == image_ext) {
                        dir_images.push_back(entry.path().string());
                        break;
                    }
                }
            }
            std::sort(dir_images.begin(), dir_images.end());
            for (auto& p : dir_images) out.push_back(std::move(p));
        } else {
            out.push_back(tok);
        }
    }
    return out;
}

class TiangangfujianServicePrivate {
public:
    explicit TiangangfujianServicePrivate(const std::string& config_path)
        : config_(FileHelper::loadTiangangfujianConfig(config_path))
    {
        pipeline_ = std::make_unique<Pipeline::TiangangfujianPipeline>(config_);
    }

    const TiangangfujianServerConfig& config() const { return config_; }

    std::string handleRequest(const std::string& req_body)
    {
        std::lock_guard<std::mutex> lock(mtx_);

        time_t currentTime = time(NULL);
        char chCurrentTime[256];
        strftime(chCurrentTime, sizeof(chCurrentTime), "%Y%m%d", localtime(&currentTime));
        std::string filename = std::string(chCurrentTime) + "@Tiangangfujian.txt";
        std::string fileFullName = config_.log_dir + "\\" + filename;
        FileHelper::ensureDirectoryExists(config_.log_dir);
        std::ofstream fout;
        fout.open(fileFullName.c_str(), std::ios::app);

        int station_id = 0;
        std::string heat_number;
        std::string picture_path;

        try {
            json req_json = json::parse(req_body);
            heat_number = req_json.value("heat_number", "");
            picture_path = req_json.value("picture_path", "");
            if (req_json.contains("station_id")) {
                const auto& v = req_json["station_id"];
                station_id = v.is_string() ? std::stoi(v.get<std::string>()) : v.get<int>();
            }
        } catch (...) {
            fout << "Failed to parse request body" << std::endl;
        }

        fout << "recv station:" << station_id
             << " heat:" << heat_number
             << " path:" << picture_path << std::endl;

        // 支持多路径（'#' 分隔）与文件夹路径：文件夹自动展开为其中的图片
        std::vector<std::string> picture_paths = expandPicturePaths(picture_path);
        if (picture_paths.empty()) {
            // 保底：路径为空/无法解析时仍走单图分支，返回 NG 结果
            picture_paths.push_back(picture_path);
        }
        fout << "infer " << picture_paths.size() << " image(s)" << std::endl;

        json root;
        root["station_id"] = station_id;
        json all_results = json::array();
        for (int pic_number = 0; pic_number < (int)picture_paths.size(); pic_number++) {
            all_results.push_back(
                buildResult(picture_paths[pic_number], station_id, pic_number + 1, false, fout, ""));
        }
        root["all_results"] = all_results;

        std::cout << "[RESULT] " << root.dump() << std::endl;
        fout.close();

        return root.dump();
    }

    int runLocalTest(const std::string& image_path,
                     const std::string& heat_number,
                     int station_id,
                     const std::string& out_dir)
    {
        // 本地测试结果输出目录：未指定时用当前目录下的 tiangangfujian_result/
        std::string local_out_dir = out_dir.empty() ? "tiangangfujian_result" : out_dir;
        FileHelper::ensureDirectoryExists(local_out_dir);

        std::cout << "=== Local Test Mode ===" << std::endl;
        std::cout << "  image:   " << image_path << std::endl;
        std::cout << "  heat:    " << heat_number << std::endl;
        std::cout << "  station: " << station_id << std::endl;
        std::cout << "  device:  " << config_.device << std::endl;
        std::cout << "  out_dir: " << local_out_dir << std::endl;
        std::cout << std::endl;

        // 支持多路径（'#' 分隔）与文件夹路径：文件夹自动展开为其中的图片
        std::vector<std::string> picture_paths = expandPicturePaths(image_path);
        if (picture_paths.empty()) {
            picture_paths.push_back(image_path);
        }
        std::cout << "[INFO] infer " << picture_paths.size() << " image(s)" << std::endl;

        auto start = std::chrono::high_resolution_clock::now();
        std::ofstream fout;  // 本地测试不写日志
        json all_results = json::array();
        bool any_ng = false;
        for (int pic_number = 0; pic_number < (int)picture_paths.size(); pic_number++) {
            json item = buildResult(picture_paths[pic_number], station_id, pic_number + 1,
                                    true, fout, local_out_dir);
            if (item.value("state_flag", "NG") == "NG") any_ng = true;
            all_results.push_back(item);
        }
        json root;
        root["station_id"] = station_id;
        root["all_results"] = all_results;
        auto end = std::chrono::high_resolution_clock::now();
        auto total_ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();

        std::cout << std::endl;
        std::cout << "=== Result ===" << std::endl;
        std::cout << root.dump(2) << std::endl;
        std::cout << "total time: " << total_ms << " ms" << std::endl;

        // state_flag=NG（读图失败或 OCR 无结果）返回 1，便于批量测试汇总
        return any_ng ? 1 : 0;
    }

private:
    // 单图处理，返回单个结果 item（同 fujian）：
    //   {picture_id, state_flag, zifu_type="Penma", penma_version="new",
    //    result, picture_path}
    //   由调用方循环多张图片后组装 {station_id, all_results:[...]}；
    //   图像解析失败 / OCR 无结果 -> state_flag=NG, result=""，
    //   picture_path：成功时为结果图路径，失败时为请求的图片路径
    json buildResult(const std::string& picture_path,
                     int station_id, int picture_id, bool verbose,
                     std::ofstream& fout,
                     const std::string& out_dir)
    {
        json item;
        item["picture_id"] = picture_id;
        item["zifu_type"] = "Penma";
        item["penma_version"] = "new";

        // NG：result 置空，picture_path 填请求的图片路径
        auto ngResult = [&](const std::string& path) {
            item["state_flag"] = "NG";
            item["result"] = "";
            item["picture_path"] = path;
            return item;
        };

        cv::Mat src_img = cv::imread(picture_path);
        if (!src_img.data) {
            fout << "detect failed! empty image: " << picture_path << std::endl;
            return ngResult(picture_path);
        }

        Pipeline::TiangangfujianPipelineResult pr = pipeline_->process(src_img, verbose);

        // 结果图保存路径：本地测试用 out_dir，服务端用 result_dir；
        // 服务端文件名带 picture_id，多张图同一秒内不互相覆盖
        std::string save_path;
        std::string stem;
        if (verbose) {
            stem = std::filesystem::path(picture_path).stem().string();
            if (stem.empty()) stem = "result";
            save_path = out_dir + "/" + stem + "_result.jpg";
        } else {
            time_t currtime = time(NULL);
            tm* t = localtime(&currtime);
            std::string folderPath = cv::format("%s\\station_%02d\\%d%02d%02d",
                config_.result_dir.c_str(), station_id,
                t->tm_year + 1900, t->tm_mon + 1, t->tm_mday);
            FileHelper::ensureDirectoryExists(folderPath);

            save_path = cv::format(
                "%s\\station_%02d\\%d%02d%02d\\%d%02d%02d%02d%02d%02d_%d.jpg",
                config_.result_dir.c_str(), station_id,
                t->tm_year + 1900, t->tm_mon + 1, t->tm_mday,
                t->tm_year + 1900, t->tm_mon + 1, t->tm_mday,
                t->tm_hour, t->tm_min, t->tm_sec, picture_id);
        }

        if (!pr.annotated_image.empty()) {
            cv::imwrite(save_path, pr.annotated_image);
        } else {
            cv::imwrite(save_path, src_img);
        }
        if (verbose) {
            std::cout << "[INFO] Annotated image saved: " << save_path << std::endl;
        }

        // 保存断面框裁剪图（section_crop_dir 为空则不保存）
        if (!config_.section_crop_dir.empty() && !pr.sections.empty()) {
            for (int i = 0; i < (int)pr.sections.size(); i++) {
                if (pr.sections[i].section_image.empty()) continue;
                std::string crop_path;
                if (verbose) {
                    crop_path = cv::format("%s/%s_sec_%02d.jpg",
                        out_dir.c_str(), stem.c_str(), i + 1);
                } else {
                    time_t currtime = time(NULL);
                    tm* t = localtime(&currtime);
                    std::string cropFolder = cv::format("%s\\station_%02d\\%d%02d%02d",
                        config_.section_crop_dir.c_str(), station_id,
                        t->tm_year + 1900, t->tm_mon + 1, t->tm_mday);
                    FileHelper::ensureDirectoryExists(cropFolder);
                    crop_path = cv::format(
                        "%s\\station_%02d\\%d%02d%02d\\%d%02d%02d%02d%02d%02d_%d_sec_%02d.jpg",
                        config_.section_crop_dir.c_str(), station_id,
                        t->tm_year + 1900, t->tm_mon + 1, t->tm_mday,
                        t->tm_year + 1900, t->tm_mon + 1, t->tm_mday,
                        t->tm_hour, t->tm_min, t->tm_sec, picture_id, i + 1);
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
            int char_idx = 0;
            for (int i = 0; i < (int)pr.sections.size(); i++) {
                for (int ci = 0; ci < (int)pr.sections[i].chars.size(); ci++) {
                    const auto& chr = pr.sections[i].chars[ci];
                    if (chr.image_after_flip.empty()) continue;
                    std::string crop_path;
                    if (verbose) {
                        crop_path = cv::format("%s/%s_sec_%02d_char_%02d.jpg",
                            out_dir.c_str(), stem.c_str(), i + 1, ci + 1);
                    } else {
                        time_t currtime = time(NULL);
                        tm* t = localtime(&currtime);
                        std::string cropFolder = cv::format("%s\\station_%02d\\%d%02d%02d",
                            config_.char_crop_dir.c_str(), station_id,
                            t->tm_year + 1900, t->tm_mon + 1, t->tm_mday);
                        FileHelper::ensureDirectoryExists(cropFolder);
                        crop_path = cv::format(
                            "%s\\station_%02d\\%d%02d%02d\\%d%02d%02d%02d%02d%02d_%d_sec_%02d_char_%02d.jpg",
                            config_.char_crop_dir.c_str(), station_id,
                            t->tm_year + 1900, t->tm_mon + 1, t->tm_mday,
                            t->tm_year + 1900, t->tm_mon + 1, t->tm_mday,
                            t->tm_hour, t->tm_min, t->tm_sec, picture_id, i + 1, ci + 1);
                    }
                    cv::imwrite(crop_path, chr.image_after_flip);
                    char_idx++;
                    if (verbose) {
                        std::cout << "[INFO] Char crop saved: " << crop_path << std::endl;
                    } else {
                        fout << "char crop saved: " << crop_path << std::endl;
                    }
                }
            }
            (void)char_idx;
        }

        item["state_flag"] = pr.all_results.empty() ? "NG" : "OK";
        item["result"] = pr.all_results;
        item["picture_path"] = save_path;

        return item;
    }

    TiangangfujianServerConfig config_;
    std::unique_ptr<Pipeline::TiangangfujianPipeline> pipeline_;
    std::mutex mtx_;
};

TiangangfujianService::TiangangfujianService(const std::string& config_path)
    : m_pHandle(std::make_shared<TiangangfujianServicePrivate>(config_path))
{
}

TiangangfujianService::~TiangangfujianService() = default;

const TiangangfujianServerConfig& TiangangfujianService::config() const
{
    return m_pHandle->config();
}

std::string TiangangfujianService::handleRequest(const std::string& req_body)
{
    return m_pHandle->handleRequest(req_body);
}

int TiangangfujianService::runLocalTest(const std::string& image_path,
                                        const std::string& heat_number,
                                        int station_id,
                                        const std::string& out_dir)
{
    return m_pHandle->runLocalTest(image_path, heat_number, station_id, out_dir);
}

} // namespace JHDeepCore
