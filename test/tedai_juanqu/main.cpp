#include <stdio.h>
#include <algorithm>
#include <cstdlib>
#include <string>
#include <vector>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>

#include "httplib.h"
#include "json.hpp"
#include "JHDeepCore.h"
#include "file_utils.h"

using json = nlohmann::json;

static void printHelp(const char *progName)
{
    std::cout << "Usage: " << progName << " [options]" << std::endl;
    std::cout << std::endl;
    std::cout << "Server mode (default):" << std::endl;
    std::cout << "  " << progName << " -c config.yaml" << std::endl;
    std::cout << std::endl;
    std::cout << "Local test mode (offline replay, no HTTP):" << std::endl;
    std::cout << "  " << progName
              << " --test -c config.yaml -m metadata.json -d image_dir" << std::endl;
    std::cout << "  (metadata.json: {station_id, pictures_information:[{camera_id, file_key}]};" << std::endl;
    std::cout << "   image_dir contains one image file per file_key)" << std::endl;
    std::cout << std::endl;
    std::cout << "Sequence replay mode (offline, per-frame, for flicker logs):" << std::endl;
    std::cout << "  " << progName << " --seq <frames_dir> -c config.yaml" << std::endl;
    std::cout << "  (frames_dir contains ordered subdirs, each with metadata.json + images;" << std::endl;
    std::cout << "   set debug_log_enable: true to emit tedai_debug_YYYYMMDD.jsonl)" << std::endl;
    std::cout << std::endl;
    std::cout << "Images direct mode (site quick test, no json needed):" << std::endl;
    std::cout << "  " << progName << " --imgs <img1> <img2> ... -c config.yaml --camera <id>" << std::endl;
    std::cout << "  (each image = one request, processed in the given order as the" << std::endl;
    std::cout << "   same camera; prints per-frame region counts and enter/leave events)" << std::endl;
    std::cout << std::endl;
    std::cout << "Options:" << std::endl;
    std::cout << "  -c, --config  Path to config YAML file (default: config.yaml)" << std::endl;
    std::cout << "  --test        Run in local test mode" << std::endl;
    std::cout << "  --seq         Sequence replay mode; next arg is frames dir" << std::endl;
    std::cout << "  --imgs        Images direct mode; following args are image paths" << std::endl;
    std::cout << "  --camera      Camera id for --imgs mode (default 1)" << std::endl;
    std::cout << "  -m, --meta    metadata JSON file for local test" << std::endl;
    std::cout << "  -d, --dir     Image directory for local test" << std::endl;
    std::cout << "  -h, --help    Show this help" << std::endl;
}

// 逐帧结果打印：区域计数 + 进入/离开事件（seq/images 两种回放模式共用）
static void printFrameResult(const std::string &prefix, const std::string &result)
{
    std::cout << prefix;
    json resp = json::parse(result, nullptr, false);
    if (!resp.is_discarded() && resp.contains("all_results")) {
        for (const auto &cam : resp["all_results"]) {
            int cid = cam.value("camera_id", -1);
            std::cout << " | cam" << cid;
            if (cam.contains("single_camera_results")) {
                for (const auto &roi : cam["single_camera_results"]) {
                    std::cout << " " << roi.value("roi_id", std::string("?")) << "="
                              << roi.value("roi_boxCount", -1);
                }
            }
        }
    }
    // 进入/离开事件逐条打印（回放排查用）
    if (!resp.is_discarded() && resp.contains("events")) {
        for (const auto &ev : resp["events"]) {
            std::cout << " | event " << ev.value("type", std::string("?"))
                      << " cam" << ev.value("camera_id", -1)
                      << " " << ev.value("roi_id", std::string("?"))
                      << " center=(" << ev.value("x", -1) << ","
                      << ev.value("y", -1) << ")";
        }
    }
    std::cout << std::endl;
}

// 读取整个文件到字符串
static bool readFileContent(const std::string &path, std::string &content)
{
    std::ifstream fin(path, std::ios::binary);
    if (!fin.is_open()) return false;
    std::ostringstream ss;
    ss << fin.rdbuf();
    content = ss.str();
    return true;
}

// 本地测试：从 metadata 文件与图片目录构造 (metadata, files)。
// 若设置了环境变量 JHDEEP_LOOP=N（N>1），同一批数据连续跑 N 次
// （每轮 handleRequest 内部会打印 [TIME] pipeline process，用于压测找最快）。
static int runLocalTest(JHDeepCore::TedaiJuanquService &service,
                        const std::string &meta_path, const std::string &image_dir)
{
    std::string metadata;
    if (!readFileContent(meta_path, metadata)) {
        std::cerr << "[ERROR] cannot read metadata file: " << meta_path << std::endl;
        return 1;
    }

    std::map<std::string, std::string> files;
    json root = json::parse(metadata, nullptr, false);
    if (root.is_discarded() || !root.contains("pictures_information")) {
        std::cerr << "[ERROR] invalid metadata json" << std::endl;
        return 1;
    }
    for (const auto &item : root["pictures_information"]) {
        if (!item.is_object() || !item.contains("file_key")) continue;
        std::string file_key = item["file_key"].get<std::string>();
        std::string content;
        std::string path = image_dir + "/" + file_key;
        if (!readFileContent(path, content)) {
            std::cerr << "[WARN] image not found: " << path << std::endl;
            continue;
        }
        files[file_key] = content;
    }

    int loop = 1;
    if (const char *env = getenv("JHDEEP_LOOP")) {
        int n = atoi(env);
        if (n > 0) loop = n;
    }
    if (loop > 1) {
        std::cout << "[INFO] JHDEEP_LOOP=" << loop
                  << ", repeating same request (watch [TIME] pipeline process)"
                  << std::endl;
    }

    std::string result;
    for (int i = 0; i < loop; i++) {
        if (loop > 1) std::cout << "--- iteration " << (i + 1) << "/" << loop
                                << " ---" << std::endl;
        auto start = std::chrono::high_resolution_clock::now();
        result = service.handleRequest(metadata, files);
        auto end = std::chrono::high_resolution_clock::now();
        auto total_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
        std::cout << "total time: " << total_ms << " ms" << std::endl;
    }

    std::cout << "=== Result (last iteration) ===" << std::endl;
    std::cout << result << std::endl;
    return 0;
}

// 序列回放：frames_dir 下按名称排序的子目录，每个子目录是一次请求
// （metadata.json + 该请求引用的图片）。逐帧调用 handleRequest，形成时序，
// 配合 debug_log_enable 生成 tedai_debug_YYYYMMDD.jsonl 供离线分析。
// 每帧打印 camera1/2/3 各区域 roi_boxCount 摘要，便于肉眼快速看抖动。
static int runSequenceTest(JHDeepCore::TedaiJuanquService &service,
                           const std::string &seq_dir)
{
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::is_directory(seq_dir, ec)) {
        std::cerr << "[ERROR] sequence dir not found: " << seq_dir << std::endl;
        return 1;
    }

    std::vector<fs::path> frames;
    for (const auto &entry : fs::directory_iterator(seq_dir, ec)) {
        if (entry.is_directory()) frames.push_back(entry.path());
    }
    std::sort(frames.begin(), frames.end());
    if (frames.empty()) {
        std::cerr << "[ERROR] no frame subdirectories under: " << seq_dir << std::endl;
        return 1;
    }
    std::cout << "[INFO] sequence frames: " << frames.size() << std::endl;

    int idx = 0;
    for (const auto &frame_dir : frames) {
        std::string metadata_path = (frame_dir / "metadata.json").string();
        if (!fs::exists(metadata_path, ec)) {
            for (const auto &f : fs::directory_iterator(frame_dir, ec)) {
                if (f.path().extension() == ".json") {
                    metadata_path = f.path().string();
                    break;
                }
            }
        }
        std::string metadata;
        if (!readFileContent(metadata_path, metadata)) {
            std::cerr << "[WARN] frame " << idx
                      << " metadata not found: " << metadata_path << std::endl;
            idx++;
            continue;
        }

        json root = json::parse(metadata, nullptr, false);
        std::map<std::string, std::string> files;
        if (!root.is_discarded() && root.contains("pictures_information")) {
            for (const auto &item : root["pictures_information"]) {
                if (!item.is_object() || !item.contains("file_key")) continue;
                std::string key = item["file_key"].get<std::string>();
                std::string content;
                if (readFileContent((frame_dir / key).string(), content)) {
                    files[key] = content;
                } else {
                    std::cerr << "[WARN] frame " << idx
                              << " image not found: " << (frame_dir / key).string()
                              << std::endl;
                }
            }
        }

        auto start = std::chrono::high_resolution_clock::now();
        std::string result = service.handleRequest(metadata, files);
        auto end = std::chrono::high_resolution_clock::now();
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start)
                      .count();

        printFrameResult("[FRAME " + std::to_string(idx) + "] " + std::to_string(ms)
                             + " ms",
                         result);
        idx++;
    }
    std::cout << "[INFO] sequence replay done: " << idx << " frames" << std::endl;
    return 0;
}

// 命令行图片直测：--imgs <img1> <img2> ... --camera <id>
// 每张图片按给定顺序作为同一相机的一次请求，跨请求轨迹链状态保留，
// 与现场运行一致。逐帧打印区域计数与 enter/leave 事件。
static int runImagesTest(JHDeepCore::TedaiJuanquService &service,
                         std::vector<std::string> images, int camera_id)
{
    if (images.empty()) {
        std::cerr << "[ERROR] --imgs needs at least one image file" << std::endl;
        return 1;
    }
    std::sort(images.begin(), images.end());
    std::cout << "[INFO] images mode: camera=" << camera_id
              << " frames=" << images.size() << std::endl;

    int idx = 0;
    for (const auto &img_path : images) {
        std::string content;
        if (!readFileContent(img_path, content)) {
            std::cerr << "[WARN] image not found: " << img_path << std::endl;
            idx++;
            continue;
        }

        json root;
        root["station_id"] = "images_mode";
        root["pictures_information"] = json::array(
            {json{{"camera_id", camera_id}, {"file_key", img_path}}});
        std::map<std::string, std::string> files;
        files[img_path] = content;

        auto start = std::chrono::high_resolution_clock::now();
        std::string result = service.handleRequest(root.dump(), files);
        auto end = std::chrono::high_resolution_clock::now();
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(end - start)
                      .count();

        std::string stem = img_path;
        size_t slash = stem.find_last_of("/\\");
        if (slash != std::string::npos) stem = stem.substr(slash + 1);
        printFrameResult("[IMG " + std::to_string(idx) + "] " + stem + " "
                             + std::to_string(ms) + " ms",
                         result);
        idx++;
    }
    std::cout << "[INFO] images replay done: " << idx << " frames" << std::endl;
    return 0;
}

int main(int argc, char *argv[])
{
    std::string config_path = "config.yaml";
    bool test_mode = false;
    std::string test_meta;
    std::string test_dir;
    bool seq_mode = false;
    std::string seq_dir;
    bool imgs_mode = false;
    std::vector<std::string> imgs;
    int imgs_camera = 1;

    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if ((arg == "-c" || arg == "--config") && i + 1 < argc) {
            config_path = argv[++i];
        } else if (arg == "--test") {
            test_mode = true;
        } else if (arg == "--seq" && i + 1 < argc) {
            seq_mode = true;
            seq_dir = argv[++i];
        } else if (arg == "--imgs") {
            imgs_mode = true;
            // 收集后面的图片路径，直到遇到下一个 - 开头的选项
            while (i + 1 < argc && argv[i + 1][0] != '-') {
                imgs.push_back(argv[++i]);
            }
        } else if (arg == "--camera" && i + 1 < argc) {
            imgs_camera = atoi(argv[++i]);
        } else if ((arg == "-m" || arg == "--meta") && i + 1 < argc) {
            test_meta = argv[++i];
        } else if ((arg == "-d" || arg == "--dir") && i + 1 < argc) {
            test_dir = argv[++i];
        } else if (arg == "-h" || arg == "--help") {
            printHelp(argv[0]);
            return 0;
        }
    }

    if (test_mode && (test_meta.empty() || test_dir.empty())) {
        std::cerr << "[ERROR] --test mode requires -m <metadata.json> -d <image_dir>"
                  << std::endl;
        printHelp(argv[0]);
        return 1;
    }

    if (!test_mode && !seq_mode && !imgs_mode) {
        std::cout << "=== Tedai Juanqu HTTP Service ===" << std::endl;
    }
    std::cout << "[INFO] Config: " << config_path << std::endl;

    auto start_time = std::chrono::high_resolution_clock::now();
    std::unique_ptr<JHDeepCore::TedaiJuanquService> service_ptr;
    try {
        service_ptr = std::make_unique<JHDeepCore::TedaiJuanquService>(config_path);
    } catch (const std::exception &e) {
        std::cerr << "[ERROR] Failed to initialize service: " << e.what() << std::endl;
        return 1;
    }
    JHDeepCore::TedaiJuanquService &service = *service_ptr;
    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration =
        std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);
    std::cout << "[INFO] Service init time: " << duration.count() << " ms" << std::endl;
    std::cout << "[INFO] Cameras: " << service.config().cameras.size() << std::endl;

    // Eager model warmup (load + one dummy inference per model) so the first
    // real request does not pay the session/CUDA initialization cost.
    auto warmup_start = std::chrono::high_resolution_clock::now();
    bool warmup_ok = service.warmup();
    auto warmup_end = std::chrono::high_resolution_clock::now();
    std::cout << "[INFO] Model warmup: "
              << std::chrono::duration_cast<std::chrono::milliseconds>(
                     warmup_end - warmup_start)
                     .count()
              << " ms" << (warmup_ok ? "" : " (some models failed, see log)")
              << std::endl;

    if (seq_mode) {
        return runSequenceTest(service, seq_dir);
    }

    if (imgs_mode) {
        return runImagesTest(service, imgs, imgs_camera);
    }

    if (test_mode) {
        return runLocalTest(service, test_meta, test_dir);
    }

    std::cout << "[INFO] Server: " << service.config().host << ":"
              << service.config().port << std::endl;
    std::cout << "[INFO] Device: " << service.config().device << std::endl;

    httplib::Server server;

    server.Get("/hello", [](const httplib::Request &, httplib::Response &resp) {
        resp.set_content("Hello World!", "text/plain");
        resp.status = 200;
    });

    // 旧服务端点：POST /tedai_panjuan_detect，multipart metadata + 图片文件
    server.Post(service.config().url_path,
        [&service](const httplib::Request &req, httplib::Response &res) {
            std::string metadata;
            if (req.has_file("metadata")) {
                metadata = req.get_file_value("metadata").content;
            }
            std::map<std::string, std::string> files;
            for (const auto &kv : req.files) {
                files[kv.first] = kv.second.content;
            }
            std::string result = service.handleRequest(metadata, files);
            // 旧服务响应 Content-Type 为 text/plain，保持兼容
            res.set_content(result, "text/plain");
        });

    server.Get("/stop", [&](const httplib::Request &, httplib::Response &) {
        std::cout << "[INFO] Received stop signal." << std::endl;
        server.stop();
    });

    server.set_error_handler([](const httplib::Request &, httplib::Response &res) {
        char buf[BUFSIZ];
        snprintf(buf, sizeof(buf),
                 "<p>Error Status: <span style='color:red;'>%d</span></p>", res.status);
        res.set_content(buf, "text/html");
    });

    server.set_keep_alive_max_count(10);
    server.set_keep_alive_timeout(10);
    server.set_payload_max_length(1024 * 1024 * 512);

    std::cout << "[INFO] HTTP server start: " << service.config().host << ":"
              << service.config().port << std::endl;
    std::cout << "[INFO] POST " << service.config().url_path << std::endl;
    std::cout << "[INFO] GET  /hello" << std::endl;
    std::cout << "[INFO] GET  /stop" << std::endl;

    if (!server.listen(service.config().host, service.config().port)) {
        std::cerr << "[ERROR] Failed to start server on " << service.config().host
                  << ":" << service.config().port << std::endl;
        return 1;
    }

    std::cout << "[INFO] Server stopped." << std::endl;
    return 0;
}
