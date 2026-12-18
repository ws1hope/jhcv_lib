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
    std::vector<cv::Point> centerline;
    int bend_row = -1;
    int fit_length = 0;
    double angle_before = 0;
    double angle_after = 0;
    double sustained_offset = 0;
    double offset_threshold = 0;
    cv::Point before_start, before_end, after_start, after_end;
};

WangangDetection detectWangang(const cv::Mat& mask);
void drawWangangDetection(cv::Mat& image, const cv::Rect& region, const WangangDetection& detection);
cv::Mat createWangangDiagnostic(const cv::Mat& crop, const cv::Mat& mask,
                               const cv::Rect& region, const WangangDetection& detection);

} // namespace JHDeepCore::Pipeline
