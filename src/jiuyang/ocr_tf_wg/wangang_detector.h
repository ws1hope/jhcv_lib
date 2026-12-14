#pragma once

#include <opencv2/core.hpp>
#include <vector>

namespace JHDeepCore::Pipeline {

struct WangangWindow {
    int start;
    int height;
    int reference_start; // -1 for the full-length scan
    double left_offset;
    double right_offset;
    double threshold;
    int direction;
};

struct WangangDetection {
    bool valid = false;
    bool bent = false;
    const char* reason = "No steel foreground";
    int first_row = 0;
    int baseline_start = 0;
    int baseline_end = 0;
    std::vector<cv::Point> left_edge;
    std::vector<cv::Point> right_edge;
    std::vector<cv::Point> left_baseline;
    std::vector<cv::Point> right_baseline;
    std::vector<WangangWindow> body_windows;
    std::vector<WangangWindow> tip_windows;
};

WangangDetection detectWangang(const cv::Mat& mask);
void drawWangangDetection(cv::Mat& image, const cv::Rect& region, const WangangDetection& detection);

} // namespace JHDeepCore::Pipeline
