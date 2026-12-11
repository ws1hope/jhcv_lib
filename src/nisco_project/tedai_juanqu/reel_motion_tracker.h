#pragma once

#include "file_utils.h"
#include "reel_types.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <tuple>

namespace JHDeepCore {
namespace Pipeline {

// Independent of enter/leave tracks, latches and event configuration.
class ReelMotionTracker {
    struct Track {
        ReelRect last;
        ReelPoint quiet_anchor;
        double pivot = 0;
        long long quiet_since = 0;
        int samples = 1;
        int missed = 0;
        std::string motion = "unknown";
    };
    struct State {
        long long last_ms = 0;
        bool initialized = false;
        ReelPoint q, z;
        std::vector<Track> tracks;
    };
    std::map<std::tuple<int, int, int>, State> states_;

  public:
    void update(int camera, int region, int liuzhi, std::vector<ReelRect> &boxes,
                const ReelPoint &q, const ReelPoint &z, long long now,
                const TedaiJuanquMotionConfig &cfg)
    {
        auto &st = states_[{camera, region, liuzhi}];
        const double length = std::hypot(double(z.x) - q.x, double(z.y) - q.y);
        for (auto &box : boxes) box.motion = "unknown";
        if (length < 1.0) { st = State{}; return; }
        if (!st.initialized || now <= st.last_ms ||
            now - st.last_ms > std::max(1, cfg.timeout_ms) ||
            st.q.x != q.x || st.q.y != q.y || st.z.x != z.x || st.z.y != z.y)
            st.tracks.clear();
        st.initialized = true;
        st.last_ms = now;
        st.q = q; st.z = z;
        const double ux = (double(z.x) - q.x) / length;
        const double uy = (double(z.y) - q.y) / length;
        auto projection = [&](const ReelRect &b) {
            return (b.x - double(q.x)) * ux + (b.y - double(q.y)) * uy;
        };
        // Sort all candidate pairs globally, so input order cannot let a distant
        // old track take a nearer track's detection. Fresh tracks take priority.
        struct Pair { double distance; size_t track, box; int missed; };
        std::vector<Pair> pairs;
        const double radius = std::max(1, cfg.match_radius_px);
        for (size_t t = 0; t < st.tracks.size(); ++t) {
            for (size_t b = 0; b < boxes.size(); ++b) {
                const auto &a = st.tracks[t].last;
                const auto &v = boxes[b];
                double d = std::hypot(double(a.x) - v.x, double(a.y) - v.y);
                if (d <= radius &&
                    std::max(a.width, v.width) <= 2 * std::max(1, std::min(a.width, v.width)) &&
                    std::max(a.height, v.height) <= 2 * std::max(1, std::min(a.height, v.height)))
                    pairs.push_back({d, t, b, st.tracks[t].missed});
            }
        }
        std::sort(pairs.begin(), pairs.end(), [](const Pair &a, const Pair &b) {
            return std::tie(a.missed, a.distance, a.track, a.box) <
                   std::tie(b.missed, b.distance, b.track, b.box);
        });
        std::vector<bool> used_track(st.tracks.size()), used_box(boxes.size());
        for (const auto &p : pairs) {
            if (used_track[p.track] || used_box[p.box]) continue;
            used_track[p.track] = used_box[p.box] = true;
            auto &t = st.tracks[p.track];
            auto &b = boxes[p.box];
            const double s = projection(b);
            if (t.missed) {
                // Missing observations are not evidence of stopping or motion.
                t.pivot = s; t.samples = 1; t.quiet_since = now;
                t.quiet_anchor = {b.x, b.y}; t.motion = "unknown";
            } else {
                ++t.samples;
                const int jitter = std::max(0, cfg.jitter_px);
                if (std::hypot(double(b.x) - t.quiet_anchor.x,
                               double(b.y) - t.quiet_anchor.y) > jitter) {
                    t.quiet_anchor = {b.x, b.y}; t.quiet_since = now;
                }
                const double delta = s - t.pivot;
                if (std::abs(delta) >= std::max(jitter + 1, cfg.move_px) &&
                    t.samples >= std::max(2, cfg.confirm_samples)) {
                    t.motion = delta > 0 ? "forward" : "reverse";
                    t.pivot = s; t.samples = 1;
                    t.quiet_anchor = {b.x, b.y}; t.quiet_since = now;
                } else if (now - t.quiet_since >= std::max(1, cfg.stop_ms) &&
                           t.samples >= std::max(2, cfg.confirm_samples)) {
                    t.motion = "stopped";
                }
                if ((t.motion == "forward" && s > t.pivot) ||
                    (t.motion == "reverse" && s < t.pivot)) {
                    t.pivot = s;
                }
            }
            t.last = b; t.missed = 0; b.motion = t.motion;
        }
        std::vector<Track> next;
        for (size_t t = 0; t < st.tracks.size(); ++t) {
            if (!used_track[t]) ++st.tracks[t].missed;
            if (st.tracks[t].missed <= std::max(0, cfg.max_missed))
                next.push_back(st.tracks[t]);
        }
        for (size_t b = 0; b < boxes.size(); ++b) {
            if (used_box[b]) continue;
            Track t;
            t.last = boxes[b]; t.quiet_anchor = {boxes[b].x, boxes[b].y};
            t.pivot = projection(boxes[b]); t.quiet_since = now;
            next.push_back(t);
        }
        st.tracks.swap(next);
    }
};

} // namespace Pipeline
} // namespace JHDeepCore
