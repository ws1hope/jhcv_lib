#include "wangang_detector.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <opencv2/imgproc.hpp>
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

void scanTips(const Edges& residuals, const std::vector<double>& expected_width,
                       std::vector<WangangWindow>& samples)
{
    const int length = static_cast<int>(expected_width.size());
    const int height = std::max(8, static_cast<int>(std::nearbyint(0.05 * length)));
    const int separation = static_cast<int>(std::nearbyint(0.12 * length));
    const int step = std::max(1, height / 8);
    const int quarter = length / 4;
    const int last_start = quarter - separation - height;
    if (last_start < 2 * step) return;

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
        samples.insert(samples.end(), windows.begin(), windows.end());
    }
}

constexpr double min_turn = 0.8;
constexpr double degrees_per_radian = 180.0 / CV_PI;

struct EdgeFit {
    double gradient;
    double intercept;

    double at(double y) const { return intercept + gradient * y; }
};

EdgeFit fitEdge(const std::vector<double>& edge, int start, int count)
{
    // A short contour defect must not tilt the reference used for extrapolation.
    std::vector<double> gradients;
    gradients.reserve(count * (count - 1) / 2);
    for (int a = start; a < start + count; ++a) {
        for (int b = a + 1; b < start + count; ++b) {
            gradients.push_back((edge[b] - edge[a]) / (b - a));
        }
    }
    const double gradient = quantile(std::move(gradients), 0.5);
    std::vector<double> intercepts;
    intercepts.reserve(count);
    for (int y = start; y < start + count; ++y) intercepts.push_back(edge[y] - gradient * y);
    return {gradient, quantile(std::move(intercepts), 0.5)};
}

double sustainedDeparture(const Edges& edges, const std::array<EdgeFit, 2>& reference,
                          int start, int count, int direction)
{
    // Check three non-overlapping blocks in the outer half of the comparison segment.
    double departure = 0;
    for (int block = 0; block < 3; ++block) {
        const int begin = start + count * block / 3;
        const int end = start + count * (block + 1) / 3;
        for (size_t side = 0; side < edges.size(); ++side) {
            double sum = 0;
            for (int y = begin; y < end; ++y) {
                sum += direction * (edges[side][y] - reference[side].at(y));
            }
            const double mean = sum / (end - begin);
            departure = (block == 0 && side == 0) ? mean : std::min(departure, mean);
        }
    }
    return departure;
}

void scanBends(const Edges& edges, WangangDetection& result)
{
    const int length = static_cast<int>(edges[0].size());
    const int block_size = std::max(5, length / 160);
    const int blocks = length / block_size;
    Edges smooth;
    for (int block = 0; block < blocks; ++block) {
        const int start = block * block_size;
        for (size_t side = 0; side < edges.size(); ++side) {
            smooth[side].push_back(median(edges[side], start, block_size));
        }
        result.centerline.emplace_back(
            cvRound((smooth[0].back() + smooth[1].back()) / 2),
            result.first_row + start + block_size / 2);
    }

    double best_score = -1;
    for (const int span : {std::max(10, blocks / 20), std::max(12, blocks / 10),
                           std::max(12, blocks / 5)}) {
        for (int split = span; split + span <= blocks; ++split) {
            const std::array<EdgeFit, 2> before = {
                fitEdge(smooth[0], split - span, span), fitEdge(smooth[1], split - span, span)};
            const std::array<EdgeFit, 2> after = {
                fitEdge(smooth[0], split, span), fitEdge(smooth[1], split, span)};
            const auto angle = [block_size](double gradient) {
                return std::atan(gradient / block_size) * degrees_per_radian;
            };
            const double angle_before = angle((before[0].gradient + before[1].gradient) / 2);
            const double angle_after = angle((after[0].gradient + after[1].gradient) / 2);
            const double turn = angle_after - angle_before;
            const int direction = turn >= 0 ? 1 : -1;
            const double left_turn = direction * (angle(after[0].gradient) - angle(before[0].gradient));
            const double right_turn = direction * (angle(after[1].gradient) - angle(before[1].gradient));
            if (std::min(left_turn, right_turn) < min_turn / 2) continue;

            const int outer = span / 2;
            const double offset = std::max(
                sustainedDeparture(smooth, before, split + span - outer, outer, direction),
                sustainedDeparture(smooth, after, split - span, outer, direction));
            const double width = smooth[1][split] - smooth[0][split] + 1;
            const double threshold = std::max(2.5, 0.04 * width);
            const double score = std::min(std::abs(turn) / min_turn, offset / threshold);
            if (score <= best_score) continue;

            best_score = score;
            result.bend_row = result.first_row + split * block_size;
            result.fit_length = span * block_size;
            result.angle_before = angle_before;
            result.angle_after = angle_after;
            result.sustained_offset = offset;
            result.offset_threshold = threshold;
            const auto point = [&](const std::array<EdgeFit, 2>& fit, int block) {
                return cv::Point(cvRound((fit[0].at(block) + fit[1].at(block)) / 2),
                                 result.centerline[block].y);
            };
            result.before_start = point(before, split - span);
            result.before_end = point(before, split - 1);
            result.after_start = point(after, split);
            result.after_end = point(after, split + span - 1);
        }
    }
    result.bent = best_score >= 1;
    result.reason = result.bent ? "Sustained change in steel direction"
                                : "No sustained change in steel direction";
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
        // The extrapolated legacy baselines can cross near a narrow tip.
        // Their width is used only by the comparison charts.
        expected_width.push_back(std::max(1.0, width));
        result.left_baseline.emplace_back(cvRound(baseline[0][i]), result.first_row + i);
        result.right_baseline.emplace_back(cvRound(baseline[1][i]), result.first_row + i);
    }

    const double noise_floor = 2 * quantile(std::move(middle_errors), 0.95);
    const int last_start = length - body_height;
    for (int start = 0;; start = std::min(start + body_step, last_start)) {
        const double left = median(residuals[0], start, body_height);
        const double right = median(residuals[1], start, body_height);
        const double threshold = std::max({2.0, noise_floor,
            body_width_ratio * median(expected_width, start, body_height)});
        const WangangWindow window{start, body_height, -1, left, right, threshold,
                                   pairedDirection(left, right, threshold)};
        result.body_windows.push_back(window);
        if (start == last_start) break;
    }
    scanTips(residuals, expected_width, result.tip_windows);
    result.valid = true;
    scanBends(edges, result);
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
        drawEdge(result.centerline, cv::Scalar(175, 175, 175), 1);
        if (result.bend_row >= 0) {
            cv::line(image, result.before_start + offset, result.before_end + offset,
                     cv::Scalar(255, 255, 0), 2, cv::LINE_AA);
            cv::line(image, result.after_start + offset, result.after_end + offset,
                     cv::Scalar(255, 100, 255), 2, cv::LINE_AA);
            cv::circle(image, cv::Point(result.after_start.x, result.bend_row) + offset,
                       6, status_color, 2, cv::LINE_AA);
        }
    }
    std::string label = std::string("Wangang ") + (result.bent ? "YES" : result.valid ? "NO" : "NG");
    const cv::Point text_pos(region.x + 4, std::max(20, region.y - 8));
    const auto detail = label + " - " + result.reason;
    if (cv::getTextSize(detail, cv::FONT_HERSHEY_SIMPLEX, 0.6, 1, nullptr).width <
        image.cols - text_pos.x) label = detail;
    cv::putText(image, label, text_pos, cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(), 4, cv::LINE_AA);
    cv::putText(image, label, text_pos, cv::FONT_HERSHEY_SIMPLEX, 0.6, status_color, 1, cv::LINE_AA);
}

cv::Mat createWangangDiagnostic(const cv::Mat& crop, const cv::Mat& mask,
                               const cv::Rect& region, const WangangDetection& result)
{
    const int height = std::max(1100, std::min(2400, crop.rows + 360));
    cv::Mat canvas(height, 1800, CV_8UC3, cv::Scalar(24, 24, 24));
    const cv::Scalar white(235, 235, 235), gray(155, 155, 155);
    const cv::Scalar left_color(255, 190, 70), right_color(60, 165, 255);
    auto text = [&](const std::string& value, int x, int y, cv::Scalar color) {
        cv::putText(canvas, value, {x, y}, cv::FONT_HERSHEY_SIMPLEX, 0.56, color, 1, cv::LINE_AA);
    };
    text(std::string("WANGANG diagnostic v2 | ") +
         (result.bent ? "YES" : result.valid ? "NO" : "NG") + " | " + result.reason, 20, 28, white);
    text(cv::format("Rotated ROI: x=%d y=%d w=%d h=%d | mask=%dx%d foreground=%d",
        region.x, region.y, region.width, region.height, mask.cols, mask.rows,
        mask.empty() ? 0 : cv::countNonZero(mask)), 20, 55, white);
    text("Source crop", 20, 92, white);
    text("Mask overlay (green 25%)", 320, 92, white);
    text("Centerline + fitted directions", 620, 92, white);
    auto tile = [&](const cv::Mat& input, int x, bool nearest) {
        if (input.empty()) { text("Unavailable", x, 125, gray); return; }
        cv::Mat bgr;
        if (input.channels() == 1) cv::cvtColor(input, bgr, cv::COLOR_GRAY2BGR);
        else bgr = input;
        const double scale = std::min(280.0 / bgr.cols, (height - 140.0) / bgr.rows);
        cv::Mat resized;
        cv::resize(bgr, resized, {std::max(1, cvRound(bgr.cols * scale)),
                                 std::max(1, cvRound(bgr.rows * scale))}, 0, 0,
                   nearest ? cv::INTER_NEAREST : cv::INTER_AREA);
        resized.copyTo(canvas(cv::Rect(x, 110, resized.cols, resized.rows)));
    };
    tile(crop, 20, false);
    cv::Mat mask_overlay;
    if (!mask.empty()) {
        mask_overlay = crop.clone();
        cv::Mat tint(crop.size(), crop.type(), cv::Scalar(0, 255, 0));
        cv::Mat blended;
        cv::addWeighted(crop, 0.75, tint, 0.25, 0.0, blended);
        blended.copyTo(mask_overlay, mask);
    }
    tile(mask_overlay, 320, false);
    cv::Mat overlay = crop.clone();
    drawWangangDetection(overlay, cv::Rect(cv::Point(), crop.size()), result);
    tile(overlay, 620, false);
    int y = 90;
    auto line = [&](const std::string& value) { text(value, 930, y, white); y += 25; };
    line("Pixels below refer to the original ROI, before display scaling.");
    line("Segmentation: interpolate foreground-background scores, >0=steel.");
    line("Largest connected component only; trim 2% at both ends.");
    line("Scan median-smoothed edges using adjacent segments at three scales.");
    line("Centerline turn >= 0.8 deg; each edge turns >= 0.4 deg in the same direction.");
    line("Both edges must exceed max(2.5 px, 4% width) across three outer blocks.");
    line("Cyan/magenta: fitted directions. Circle: strongest candidate split.");
    if (result.bend_row >= 0) {
        line(cv::format("Split y=%d | fit length per side=%d px", result.bend_row, result.fit_length));
        line(cv::format("Angles %.2f -> %.2f deg | change %.2f deg",
            result.angle_before, result.angle_after, result.angle_after - result.angle_before));
        line(cv::format("Sustained departure %.2f px | required %.2f px",
            result.sustained_offset, result.offset_threshold));
    } else {
        line("No candidate with consistent turns on both edges.");
    }
    line("Legacy charts below show edge offsets for comparison only.");
    line("Blue=left; orange=right; gray=+/- threshold; green=legacy hit.");
    line(cv::format("Trimmed y=%d..%d | baseline y=%d..%d",
        result.first_row, result.left_edge.empty() ? 0 : result.left_edge.back().y,
        result.baseline_start, result.baseline_end));
    auto chart = [&](const std::vector<WangangWindow>& windows, const char* title, int top) {
        text(title, 930, top, white);
        if (windows.empty()) { text("No windows (see failure reason above)", 930, top + 25, gray); return; }
        double extent = 2;
        int hits = 0;
        double min_threshold = windows.front().threshold, max_threshold = min_threshold;
        for (const auto& w : windows) {
            extent = std::max({extent, std::abs(w.left_offset), std::abs(w.right_offset), w.threshold});
            min_threshold = std::min(min_threshold, w.threshold);
            max_threshold = std::max(max_threshold, w.threshold);
            hits += w.direction != 0;
        }
        text(cv::format("hits=%d/%d threshold=%.2f..%.2f px range=+/-%.2f px",
             hits, static_cast<int>(windows.size()), min_threshold, max_threshold, extent), 930, top + 25, white);
        const int plot_top = top + 55, plot_height = (height - 560) / 2 - 145;
        const int center = 1330;
        const double scale = 350.0 / extent;
        const int length = std::max(1, static_cast<int>(result.left_edge.size()));
        cv::line(canvas, {center, plot_top}, {center, plot_top + plot_height}, gray, 1);
        for (const auto& w : windows) {
            const int row = plot_top + cvRound((w.start + w.height / 2.0) / length * plot_height);
            const int left = center + cvRound(w.left_offset * scale);
            const int right = center + cvRound(w.right_offset * scale);
            for (const int sign : {-1, 1})
                cv::circle(canvas, {center + cvRound(sign * w.threshold * scale), row}, 2, gray, -1);
            cv::circle(canvas, {left, row}, 3, left_color, -1);
            cv::circle(canvas, {right, row}, 3, right_color, -1);
            if (w.direction) cv::circle(canvas, {945, row}, 3, cv::Scalar(80, 230, 90), -1);
        }
        const auto strongest = std::max_element(windows.begin(), windows.end(), [](const auto& a, const auto& b) {
            const auto strength = [](const auto& w) {
                return w.left_offset * w.right_offset > 0
                    ? std::min(std::abs(w.left_offset), std::abs(w.right_offset)) / w.threshold : 0.0;
            };
            return strength(a) < strength(b);
        });
        text(cv::format("Strongest paired window: y=%d h=%d ref=%d dir=%d",
            result.first_row + strongest->start, strongest->height,
            strongest->reference_start < 0 ? -1 : result.first_row + strongest->reference_start,
            strongest->direction), 930, plot_top + plot_height + 25, white);
        text(cv::format("left=%.3f right=%.3f threshold=%.3f px (candidate, not final verdict)",
            strongest->left_offset, strongest->right_offset, strongest->threshold),
            930, plot_top + plot_height + 50, white);
    };
    chart(result.body_windows, "BODY residual vs fitted baseline (top to bottom)", 470);
    chart(result.tip_windows, "TIP change vs inward reference (top to bottom)", 470 + (height - 560) / 2);
    return canvas;
}

} // namespace JHDeepCore::Pipeline
