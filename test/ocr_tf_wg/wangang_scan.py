"""Inspect end bending from a vertical steel segmentation mask."""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Window:
    start: int
    center: float
    left: float
    right: float
    width_trend: float
    threshold: float
    direction: int
    zone: str


@dataclass
class TipWindow:
    start: int
    center: float
    reference_start: int
    height: int
    left: float
    right: float
    threshold: float
    direction: int
    zone: str


def sustained_directions(windows, step):
    directions = set()
    run = []
    for window in windows:
        if window.direction == 0:
            run.clear()
            continue
        if run and window.direction != run[-1].direction:
            run.clear()
        run.append(window)
        if len(run) >= 3 and abs(run[-1].start - run[0].start) >= 2 * step:
            directions.add(window.direction)
    return directions


def end_directions(windows, step):
    # Windows are ordered from the middle toward the tip.
    third = max(1, len(windows) // 3)
    directions = set()
    for direction in sustained_directions(windows, step):
        strength = [min(direction * window.left, direction * window.right) for window in windows]
        growth = np.median(strength[-third:]) - np.median(strength[:third])
        if growth >= 0.5 * np.median([window.threshold for window in windows]):
            directions.add(direction)
    return directions


def scan_tip_changes(y, residuals, expected_width):
    """Compare short end windows with a second window farther inside the billet."""
    length = len(y)
    height = max(8, round(0.05 * length))
    separation = round(0.12 * length)
    step = max(1, height // 8)
    quarter = length // 4
    last_start = quarter - separation - height
    if last_start < 2 * step:
        return [], set()

    medians = np.median(
        np.lib.stride_tricks.sliding_window_view(residuals, height, axis=1), axis=-1
    )
    changes = medians[:, :-separation] - medians[:, separation:]
    middle = changes[:, quarter:length - quarter - separation - height + 1]
    common_change = np.where(
        middle[0] * middle[1] > 0, np.min(np.abs(middle), axis=0), 0
    )
    noise_floor = 1.25 * np.percentile(common_change, 95)
    samples = []
    directions = set()
    for zone in ("top", "bottom"):
        tip_windows = []
        for distance in range(0, last_start + 1, step):
            start = distance if zone == "top" else length - distance - height
            reference_start = start + separation if zone == "top" else start - separation
            center = start + (height - 1) / 2
            change = changes[:, start] if zone == "top" else -changes[:, start - separation]
            threshold = max(1.0, noise_floor, 0.02 * expected_width[round(center)])
            direction = 0
            # A short bend must begin near the tip and align with the global offset.
            if distance <= height / 2:
                if min(change) >= threshold and min(medians[:, start]) >= 0.5:
                    direction = 1
                elif max(change) <= -threshold and max(medians[:, start]) <= -0.5:
                    direction = -1
            tip_windows.append(
                TipWindow(int(y[start]), float(y[0] + center), int(y[reference_start]),
                          height, float(change[0]), float(change[1]), float(threshold),
                          direction, zone)
            )
        directions.update(sustained_directions(tip_windows, step))
        samples.extend(tip_windows)
    return samples, directions


def scan(mask, trim, height, step, deviation_ratio):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        raise ValueError("The mask has no foreground")
    component = labels == (1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))
    rows = np.flatnonzero(component.any(axis=1))
    discarded = int(round(len(rows) * trim))
    first, last = int(rows[0] + discarded), int(rows[-1] - discarded)
    if last - first + 1 < 4 * height:
        raise ValueError("The steel is too short for this window height")

    occupied = component[first:last + 1]
    y = np.arange(first, last + 1)
    left = occupied.argmax(axis=1)
    right = occupied.shape[1] - 1 - occupied[:, ::-1].argmax(axis=1)
    top_limit = first + 0.25 * (last - first)
    bottom_limit = last - 0.25 * (last - first)
    middle = (y >= top_limit) & (y <= bottom_limit)
    left_fit = np.polyfit(y[middle], left[middle], 1)
    right_fit = np.polyfit(y[middle], right[middle], 1)
    left_line = np.polyval(left_fit, y)
    right_line = np.polyval(right_fit, y)
    left_error = left - left_line
    right_error = right - right_line
    expected_width = right_line - left_line + 1
    if min(expected_width) <= 0:
        raise ValueError("The middle fits do not predict a positive billet width")
    noise = np.percentile(np.abs(np.concatenate((left_error[middle], right_error[middle]))), 95)
    width = right - left + 1
    starts = sorted(set(range(0, len(y) - height + 1, step)) | {len(y) - height})
    windows = []
    for offset in starts:
        region = slice(offset, offset + height)
        center = (y[offset] + y[offset + height - 1]) / 2
        left_shift = float(np.median(left_error[region]))
        right_shift = float(np.median(right_error[region]))
        threshold = max(2.0, 2.0 * noise, deviation_ratio * np.median(expected_width[region]))
        direction = int(min(left_shift, right_shift) >= threshold) - int(
            max(left_shift, right_shift) <= -threshold
        )
        zone = "top" if center < top_limit else "bottom" if center > bottom_limit else "middle"
        trend = float(np.polyfit(y[region], width[region], 1)[0] * 100)
        windows.append(Window(int(y[offset]), center, left_shift, right_shift, trend, threshold, direction, zone))

    top = end_directions([window for window in reversed(windows) if window.zone == "top"], step)
    bottom = end_directions([window for window in windows if window.zone == "bottom"], step)
    all_directions = sustained_directions(windows, step)
    ends = top | bottom
    tip_windows, tip_directions = scan_tip_changes(
        y, np.vstack((left_error, right_error)), expected_width
    )
    if len(all_directions | tip_directions) == 2:
        verdict, reason = "NO", "Sustained offsets in opposite directions"
    elif ends:
        verdict, reason = "YES", "Sustained same-side offset in an end zone"
    elif tip_directions:
        verdict, reason = "YES", "Sustained same-side change near a tip"
    elif all_directions:
        verdict, reason = "NO", "Sustained offset without enough growth toward an end"
    else:
        verdict, reason = "NO", "No sustained global offset or local tip change"
    return component, y, left_line, right_line, windows, tip_windows, verdict, reason


def write_debug_image(path, roi, component, y, left_line, right_line, windows,
                      tip_windows, verdict, reason, args):
    foreground_bottom = np.flatnonzero(component.any(axis=1))[-1]
    view_height = min(component.shape[0], foreground_bottom + 1 + round(0.10 * len(y)))
    scale = min(1.0, 1000 / view_height)
    image_width = max(1, round(component.shape[1] * scale))
    image_height = round(view_height * scale)
    x0, y0 = 20, 145
    residual_x = x0 + image_width + 94
    width_x = residual_x + 387
    chart_width = 300
    tip_x = width_x + chart_width + 52
    canvas = np.full((y0 + image_height + 63, tip_x + chart_width + 28, 3), 30, np.uint8)
    white = (230, 230, 230)
    muted = (166, 166, 166)
    left_color = (250, 190, 86)
    right_color = (101, 178, 255)
    bound_color = (171, 171, 171)
    hit_color = (114, 225, 103)

    def label(value, x, row, color=white, size=0.47):
        cv2.putText(canvas, value, (x, row), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)

    def image_y(row):
        return y0 + min(image_height - 1, round(row * scale))

    def traces(xs, ys, color):
        points = np.column_stack((xs, ys)).astype(np.int32)
        cv2.polylines(canvas, [points], False, color, 1, cv2.LINE_AA)

    label(f"WANGANG SLIDING WINDOW    {verdict}", x0, 30, size=0.77)
    label(reason, x0, 56)
    label(
        f"Trim {args.trim:.1%} per end | window {args.height}px | step {args.step}px | "
        f"offset threshold >= {args.deviation_ratio:.0%} of local width",
        x0, 80, muted,
    )
    label("Mask + baseline", x0, 110)
    label("Sliding windows", x0, 130, muted)
    label("Edge offset from baseline (px)", residual_x, 110)
    label("Left edge", residual_x, 130, left_color)
    label("Right edge", residual_x + 90, 130, right_color)
    label("Threshold", residual_x + 183, 130, bound_color)
    label("Width change (px per 100 rows)", width_x, 110)
    label("Observed", width_x, 130, (208, 215, 100))
    label("Middle baseline", width_x + 100, 130, bound_color)
    label("Local tip change (px)", tip_x, 110)
    label("Left edge", tip_x, 130, left_color)
    label("Right edge", tip_x + 90, 130, right_color)
    label("Threshold", tip_x + 183, 130, bound_color)

    mask_view = np.zeros((*component.shape, 3), dtype=np.uint8)
    if roi is None:
        mask_view[component] = (219, 219, 219)
    else:
        mask_view = roi.copy()
        mask_view[component] = (0.65 * roi[component] + 0.35 * np.array([81, 183, 103])).astype(np.uint8)
    canvas[y0:y0 + image_height, x0:x0 + image_width] = cv2.resize(
        mask_view[:view_height], (image_width, image_height), interpolation=cv2.INTER_AREA
    )
    scan_x = x0 + image_width + 9
    for window in windows:
        row = image_y(window.center)
        is_candidate = window.direction and window.zone != "middle"
        color = hit_color if is_candidate else (104, 104, 104)
        cv2.line(canvas, (scan_x, row), (scan_x + 17, row), color, 1)

    for row, text in ((y[0], "START"), (y[-1], "END")):
        plot_row = image_y(row)
        cv2.line(canvas, (x0, plot_row), (scan_x + 17, plot_row), right_color, 1)
        label(text, scan_x + 20, plot_row + 4, right_color, 0.39)

    middle_windows = [window for window in windows if window.zone == "middle"]
    for row in (y[0] + 0.25 * (y[-1] - y[0]), y[-1] - 0.25 * (y[-1] - y[0])):
        plot_row = image_y(row)
        cv2.line(canvas, (scan_x, plot_row), (tip_x + chart_width, plot_row), (102, 81, 57), 1)
        label("MID", scan_x + 20, plot_row - 5, muted, 0.39)
    for window in (windows[0], middle_windows[len(middle_windows) // 2], windows[-1]):
        cv2.rectangle(canvas, (x0, image_y(window.start)),
                      (x0 + image_width - 1, image_y(window.start + args.height - 1)),
                      (120, 120, 120), 1)
    edge_y = [image_y(row) for row in y]
    traces(x0 + np.round(left_line * scale), edge_y, left_color)
    traces(x0 + np.round(right_line * scale), edge_y, right_color)

    plot_y = [image_y(window.center) for window in windows]
    residual_extent = max(max(abs(window.left), abs(window.right), window.threshold) for window in windows)
    residual_extent = max(5, int(np.ceil(residual_extent / 5)) * 5)
    residual_center = residual_x + chart_width // 2
    residual_scale = (chart_width // 2) / residual_extent
    cv2.line(canvas, (residual_center, image_y(y[0])), (residual_center, image_y(y[-1])), (74, 74, 74), 1)
    thresholds = np.array([window.threshold for window in windows]) * residual_scale
    traces(residual_center - thresholds, plot_y, bound_color)
    traces(residual_center + thresholds, plot_y, bound_color)
    traces(residual_center + np.array([window.left for window in windows]) * residual_scale, plot_y, left_color)
    traces(residual_center + np.array([window.right for window in windows]) * residual_scale, plot_y, right_color)

    trend = np.array([window.width_trend for window in windows])
    middle_trend = float((right_line[-1] - right_line[0] - left_line[-1] + left_line[0]) * 100 / (y[-1] - y[0]))
    width_extent = max(5, int(np.ceil(max(np.abs(trend).max(), abs(middle_trend)) / 5)) * 5)
    width_center = width_x + chart_width // 2
    width_scale = (chart_width // 2) / width_extent
    middle_x = round(width_center + middle_trend * width_scale)
    cv2.line(canvas, (middle_x, image_y(y[0])), (middle_x, image_y(y[-1])), bound_color, 1)
    traces(width_center + trend * width_scale, plot_y, (208, 215, 100))

    tip_center = tip_x + chart_width // 2
    tip_extent = max(2, int(np.ceil(max(
        (max(abs(w.left), abs(w.right), w.threshold) for w in tip_windows), default=0
    ))))
    tip_scale = (chart_width // 2) / tip_extent
    cv2.line(canvas, (tip_center, image_y(y[0])), (tip_center, image_y(y[-1])), (74, 74, 74), 1)
    for zone in ("top", "bottom"):
        local = [window for window in tip_windows if window.zone == zone]
        if not local:
            continue
        local_y = [image_y(window.center) for window in local]
        thresholds = np.array([window.threshold for window in local]) * tip_scale
        traces(tip_center - thresholds, local_y, bound_color)
        traces(tip_center + thresholds, local_y, bound_color)
        traces(tip_center + np.array([window.left for window in local]) * tip_scale, local_y, left_color)
        traces(tip_center + np.array([window.right for window in local]) * tip_scale, local_y, right_color)
        for window, row in zip(local, local_y):
            if window.direction:
                cv2.line(canvas, (tip_x - 19, row), (tip_x - 5, row), hit_color, 2)
        candidate = next((window for window in local if window.direction), None)
        if candidate:
            for start, color in ((candidate.start, hit_color),
                                 (candidate.reference_start, bound_color)):
                cv2.line(canvas, (x0 - 8, image_y(start)),
                         (x0 - 8, image_y(start + candidate.height - 1)), color, 3)

    axis_row = y0 + image_height + 16
    for center, extent in ((residual_center, residual_extent), (width_center, width_extent),
                           (tip_center, tip_extent)):
        label(f"-{extent}", center - chart_width // 2, axis_row, muted)
        label("0", center, axis_row, muted)
        label(f"+{extent}", center + chart_width // 2 - 23, axis_row, muted)
    label("Green ticks = candidate windows | Green/gray bars = tip/reference pair", x0, axis_row + 25, muted)
    label("5% tip window vs. a window 12% inward", tip_x, axis_row + 25, muted)
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"Cannot write debug image: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mask", type=Path, help="vertical binary mask, steel is white")
    parser.add_argument("--roi", type=Path, help="optional source crop with the same pixel coordinates")
    parser.add_argument("--output", type=Path, required=True, help="debug PNG path")
    parser.add_argument("--trim", type=float, default=0.02, help="fraction removed from each end")
    parser.add_argument("--height", type=int, default=100, help="window height in pixels")
    parser.add_argument("--step", type=int, default=20, help="window step in pixels")
    parser.add_argument("--deviation-ratio", type=float, default=0.06, help="minimum edge offset as a fraction of billet width")
    args = parser.parse_args()
    if not (0 <= args.trim < 0.25 and 2 <= args.height and 1 <= args.step <= args.height / 2 and args.deviation_ratio > 0):
        parser.error("Use trim in [0, 0.25), height >= 2, step from 1 through half the height, and a positive deviation ratio")

    mask = cv2.imread(str(args.mask), cv2.IMREAD_GRAYSCALE)
    if mask is None or not np.isin(mask, (0, 255)).all():
        parser.error("Expected a readable mask containing only pixel values 0 and 255")
    roi = None
    if args.roi:
        roi = cv2.imread(str(args.roi))
        if roi is None or roi.shape[:2] != mask.shape:
            parser.error("The ROI must be a readable image with the same dimensions as the mask")
    try:
        component, y, left_line, right_line, windows, tip_windows, verdict, reason = scan(
            mask, args.trim, args.height, args.step, args.deviation_ratio
        )
    except ValueError as error:
        parser.exit(2, f"NG - {error}\n")
    write_debug_image(args.output, roi, component, y, left_line, right_line, windows,
                      tip_windows, verdict, reason, args)
    with args.output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["start_y", "end_y", "center_y", "zone", "left_offset_px", "right_offset_px",
                         "width_change_px_per_100_rows", "threshold_px", "direction"])
        for window in windows:
            writer.writerow([window.start, window.start + args.height - 1, window.center, window.zone,
                             round(window.left, 3), round(window.right, 3), round(window.width_trend, 3),
                             round(window.threshold, 3), window.direction])
    with args.output.with_name(args.output.stem + "_tip.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["start_y", "end_y", "reference_start_y", "reference_end_y", "center_y",
                         "zone", "left_change_px", "right_change_px", "threshold_px", "direction"])
        for window in tip_windows:
            writer.writerow([window.start, window.start + window.height - 1, window.reference_start,
                             window.reference_start + window.height - 1, window.center, window.zone, round(window.left, 3),
                             round(window.right, 3), round(window.threshold, 3), window.direction])
    print(f"{verdict} - {reason} ({len(windows)} windows)")


if __name__ == "__main__":
    main()
