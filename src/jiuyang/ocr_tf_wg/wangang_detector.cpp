#include "wangang_detector.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <opencv2/imgproc.hpp>
#include <set>
#include <string>
#include <utility>

namespace JHDeepCore::Pipeline {
namespace {

constexpr double trim_fraction = 0.02;
constexpr int body_height = 100;
constexpr int body_step = 20;
constexpr double body_width_ratio = 0.06;
using Edges = std::array<std::vector<double>, 2>;

double quantile(std::vector<double> values, double fraction)
{
    const double index = fraction * (values.size() - 1);
    const auto lower = static_cast<size_t>(index);
    const auto upper = static_cast<size_t>(std::ceil(index));
    std::nth_element(values.begin(), values.begin() + lower, values.end());
    const double value = values[lower];
    if (lower == upper) return value;
    return value + (index - lower) *
        (*std::min_element(values.begin() + upper, values.end()) - value);
}

double median(const std::vector<double>& values, int start, int height)
{
    return quantile(std::vector<double>(values.begin() + start, values.begin() + start + height), 0.5);
}

double slope(const std::vector<double>& values, int start, int height)
{
    const double center = (height - 1) / 2.0;
    double covariance = 0;
    for (int i = 0; i < height; ++i) {
        covariance += (i - center) * values[start + i];
    }
    return covariance / (static_cast<double>(height) * (height * static_cast<double>(height) - 1) / 12);
}

int pairedDirection(double left, double right, double threshold)
{
    if (std::min(left, right) >= threshold) return 1;
    if (std::max(left, right) <= -threshold) return -1;
    return 0;
}

std::set<int> sustainedDirections(const std::vector<WangangWindow>& windows, int step)
{
    std::set<int> directions;
    int run_length = 0;
    int run_start = 0;
    int previous = 0;
    for (const auto& window : windows) {
        if (window.direction != previous || window.direction == 0) {
            run_start = window.start;
            run_length = 0;
        }
        previous = window.direction;
        if (previous != 0 && ++run_length >= 3 && std::abs(window.start - run_start) >= 2 * step) {
            directions.insert(previous);
        }
    }
    return directions;
}

bool offsetGrowsTowardEnd(const std::vector<WangangWindow>& windows)
{
    const int third = std::max(1, static_cast<int>(windows.size()) / 3);
    for (const int direction : sustainedDirections(windows, body_step)) {
        std::vector<double> offsets;
        std::vector<double> thresholds;
        for (const auto& window : windows) {
            offsets.push_back(std::min(direction * window.left_offset, direction * window.right_offset));
            thresholds.push_back(window.threshold);
        }
        const auto count = static_cast<int>(offsets.size());
        if (median(offsets, count - third, third) - median(offsets, 0, third) >=
            0.5 * quantile(std::move(thresholds), 0.5)) {
            return true;
        }
    }
    return false;
}

std::set<int> scanTips(const Edges& residuals, const std::vector<double>& expected_width,
                       std::vector<WangangWindow>& samples)
{
    const int length = static_cast<int>(expected_width.size());
    const int height = std::max(8, static_cast<int>(std::nearbyint(0.05 * length)));
    const int separation = static_cast<int>(std::nearbyint(0.12 * length));
    const int step = std::max(1, height / 8);
    const int quarter = length / 4;
    const int last_start = quarter - separation - height;
    if (last_start < 2 * step) return {};

    Edges medians;
    for (size_t side = 0; side < medians.size(); ++side) {
        for (int start = 0; start <= length - height; ++start) {
            medians[side].push_back(median(residuals[side], start, height));
        }
    }
    std::vector<double> middle_changes;
    for (int i = quarter; i <= length - quarter - separation - height; ++i) {
        const double left = medians[0][i] - medians[0][i + separation];
        const double right = medians[1][i] - medians[1][i + separation];
        middle_changes.push_back(left * right > 0 ? std::min(std::abs(left), std::abs(right)) : 0);
    }
    const double noise_floor = 1.25 * quantile(std::move(middle_changes), 0.95);

    std::set<int> found;
    for (const bool bottom : {false, true}) {
        std::vector<WangangWindow> windows;
        for (int distance = 0; distance <= last_start; distance += step) {
            const int start = bottom ? length - distance - height : distance;
            const int reference = bottom ? start - separation : start + separation;
            const int center = static_cast<int>(std::nearbyint(start + (height - 1) / 2.0));
            const double left = medians[0][start] - medians[0][reference];
            const double right = medians[1][start] - medians[1][reference];
            const double threshold = std::max({1.0, noise_floor, 0.02 * expected_width[center]});
            int direction = pairedDirection(left, right, threshold);
            if (distance > height / 2.0 ||
                direction != pairedDirection(medians[0][start], medians[1][start], 0.5)) {
                direction = 0;
            }
            windows.push_back({start, height, reference, left, right, threshold, direction});
        }
        const auto sustained = sustainedDirections(windows, step);
        found.insert(sustained.begin(), sustained.end());
        samples.insert(samples.end(), windows.begin(), windows.end());
    }
    return found;
}

} // namespace

WangangDetection detectWangang(const cv::Mat& mask)
{
    WangangDetection result;
    if (mask.empty()) return result;

    cv::Mat labels, stats, centroids;
    const int count = cv::connectedComponentsWithStats(mask, labels, stats, centroids);
    if (count < 2) return result;
    int largest = 1;
    for (int i = 2; i < count; ++i) {
        if (stats.at<int>(i, cv::CC_STAT_AREA) > stats.at<int>(largest, cv::CC_STAT_AREA)) largest = i;
    }
    const int component_height = stats.at<int>(largest, cv::CC_STAT_HEIGHT);
    const int trim = static_cast<int>(std::nearbyint(trim_fraction * component_height));
    const int length = component_height - 2 * trim;
    if (length < 4 * body_height) {
        result.reason = "Steel is too short for the scan";
        return result;
    }
    const int x_min = stats.at<int>(largest, cv::CC_STAT_LEFT);
    const int x_max = x_min + stats.at<int>(largest, cv::CC_STAT_WIDTH) - 1;
    result.first_row = stats.at<int>(largest, cv::CC_STAT_TOP) + trim;
    const double top_limit = 0.25 * (length - 1);
    const double bottom_limit = 0.75 * (length - 1);
    const int mid_start = static_cast<int>(std::ceil(top_limit));
    const int mid_end = static_cast<int>(std::floor(bottom_limit));
    const int mid_height = mid_end - mid_start + 1;
    result.baseline_start = result.first_row + mid_start;
    result.baseline_end = result.first_row + mid_end;

    Edges edges;
    for (int i = 0; i < length; ++i) {
        const int y = result.first_row + i;
        const int* row = labels.ptr<int>(y);
        const int left = static_cast<int>(std::find(row + x_min, row + x_max + 1, largest) - row);
        const auto right_start = std::make_reverse_iterator(row + x_max + 1);
        const auto right_end = std::make_reverse_iterator(row + x_min);
        const int right = x_max - static_cast<int>(std::find(right_start, right_end, largest) - right_start);
        edges[0].push_back(left);
        edges[1].push_back(right);
        result.left_edge.emplace_back(left, y);
        result.right_edge.emplace_back(right, y);
    }
    Edges residuals;
    Edges baseline;
    std::vector<double> middle_errors;
    for (size_t side = 0; side < edges.size(); ++side) {
        const auto& edge = edges[side];
        const double gradient = slope(edge, mid_start, mid_height);
        double intercept = 0;
        for (int i = mid_start; i <= mid_end; ++i) intercept += edge[i] - gradient * i;
        intercept /= mid_height;
        for (int i = 0; i < length; ++i) {
            const double expected = intercept + gradient * i;
            const double error = edge[i] - expected;
            baseline[side].push_back(expected);
            residuals[side].push_back(error);
            if (i >= mid_start && i <= mid_end) middle_errors.push_back(std::abs(error));
        }
    }
    std::vector<double> expected_width;
    for (int i = 0; i < length; ++i) {
        const double width = baseline[1][i] - baseline[0][i] + 1;
        if (width <= 0) {
            result.reason = "Baseline does not predict a positive steel width";
            return result;
        }
        expected_width.push_back(width);
        result.left_baseline.emplace_back(cvRound(baseline[0][i]), result.first_row + i);
        result.right_baseline.emplace_back(cvRound(baseline[1][i]), result.first_row + i);
    }

    const double noise_floor = 2 * quantile(std::move(middle_errors), 0.95);
    std::vector<WangangWindow> top;
    std::vector<WangangWindow> bottom;
    const int last_start = length - body_height;
    for (int start = 0;; start = std::min(start + body_step, last_start)) {
        const double center = start + (body_height - 1) / 2.0;
        const double left = median(residuals[0], start, body_height);
        const double right = median(residuals[1], start, body_height);
        const double threshold = std::max({2.0, noise_floor,
            body_width_ratio * median(expected_width, start, body_height)});
        const WangangWindow window{start, body_height, -1, left, right, threshold,
                                   pairedDirection(left, right, threshold)};
        result.body_windows.push_back(window);
        if (center < top_limit) top.push_back(window);
        if (center > bottom_limit) bottom.push_back(window);
        if (start == last_start) break;
    }
    std::reverse(top.begin(), top.end());
    const auto local_directions = scanTips(residuals, expected_width, result.tip_windows);
    auto directions = sustainedDirections(result.body_windows, body_step);
    directions.insert(local_directions.begin(), local_directions.end());
    result.valid = true;
    if (directions.size() == 2) {
        result.reason = "Sustained offsets in opposite directions";
    } else if (offsetGrowsTowardEnd(top) || offsetGrowsTowardEnd(bottom)) {
        result.bent = true;
        result.reason = "Sustained same-side offset";
    } else if (!local_directions.empty()) {
        result.bent = true;
        result.reason = "Sustained same-side change near a tip";
    } else {
        result.reason = "No sustained end bend";
    }
    return result;
}

void drawWangangDetection(cv::Mat& image, const cv::Rect& region, const WangangDetection& result)
{
    const cv::Scalar blue(255, 190, 70), orange(60, 165, 255), gray(195, 195, 195);
    const cv::Scalar status_color = result.bent ? cv::Scalar(20, 40, 255)
        : result.valid ? cv::Scalar(80, 230, 90) : cv::Scalar(0, 185, 255);
    const auto offset = region.tl();
    if (result.valid) {
        const auto drawEdge = [&](std::vector<cv::Point> points, const cv::Scalar& color, int thickness) {
            for (auto& point : points) point += offset;
            cv::polylines(image, points, false, color, thickness, cv::LINE_AA);
        };
        drawEdge(result.left_edge, gray, 1);
        drawEdge(result.right_edge, gray, 1);
        drawEdge(result.left_baseline, blue, 2);
        drawEdge(result.right_baseline, orange, 2);
        for (const int y : {result.first_row, result.baseline_start, result.baseline_end,
                           result.left_edge.back().y}) {
            const int i = y - result.first_row;
            cv::line(image, result.left_baseline[i] + offset, result.right_baseline[i] + offset,
                     gray, 2, cv::LINE_AA);
        }
        const auto mark = [&](const std::vector<WangangWindow>& windows, const cv::Scalar& color) {
            for (const auto& window : windows) {
                if (!window.direction) continue;
                const int i = window.start + window.height / 2;
                cv::line(image, result.left_edge[i] + offset + cv::Point(-8, 0),
                         result.right_edge[i] + offset + cv::Point(8, 0), color, 2, cv::LINE_AA);
                if (window.reference_start >= 0) {
                    const int ref = window.reference_start + window.height / 2;
                    cv::line(image, result.left_edge[ref] + offset, result.right_edge[ref] + offset,
                             gray, 1, cv::LINE_AA);
                }
            }
        };
        mark(result.body_windows, orange);
        mark(result.tip_windows, cv::Scalar(80, 235, 110));
    }
    std::string label = std::string("Wangang ") + (result.bent ? "YES" : result.valid ? "NO" : "NG");
    const cv::Point text_pos(region.x + 4, std::max(20, region.y - 8));
    const auto detail = label + " - " + result.reason;
    if (cv::getTextSize(detail, cv::FONT_HERSHEY_SIMPLEX, 0.6, 1, nullptr).width <
        image.cols - text_pos.x) label = detail;
    cv::putText(image, label, text_pos, cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(), 4, cv::LINE_AA);
    cv::putText(image, label, text_pos, cv::FONT_HERSHEY_SIMPLEX, 0.6, status_color, 1, cv::LINE_AA);
}

} // namespace JHDeepCore::Pipeline
