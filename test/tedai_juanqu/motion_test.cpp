#include "reel_motion_tracker.h"
#include <cstdlib>
#include <iostream>
using namespace JHDeepCore;
using namespace JHDeepCore::Pipeline;
int failures = 0;
void check(bool ok, const char *name) {
    if (!ok) { ++failures; std::cerr << "FAIL: " << name << '\n'; }
}
ReelRect box(int x, int y = 100) {
    ReelRect b; b.x = x; b.y = y; b.width = b.height = 100; return b;
}
int main() {
    TedaiJuanquMotionConfig cfg;
    ReelMotionTracker tracker;
    auto step = [&](int x, long long ms, int camera = 1, int region = 0) {
        std::vector<ReelRect> v{box(x)};
        tracker.update(camera, region, 1, v, {0,100}, {1000,100}, ms, cfg);
        return v[0].motion;
    };
    check(step(100, 100) == "unknown", "first sight");
    check(step(110, 200) == "unknown", "confirmation samples");
    check(step(120, 300) == "forward", "forward");
    step(130, 400);
    step(125, 500);
    check(step(110, 600) == "reverse", "reverse after forward");
    for (int i = 1; i <= 12; ++i) step(110 + (i % 2 ? 3 : -3), 600 + i * 100);
    check(step(110, 1900) == "stopped", "jitter does not accumulate as movement");
    step(120, 2000);
    check(step(135, 2100) == "forward", "resume");
    check(step(135, 8000) == "unknown", "timeout resets");
    check(step(135, 8100, 2) == "unknown", "camera isolation");
    check(step(135, 8200, 1, 1) == "unknown", "region isolation");
    std::vector<ReelRect> v{box(135)};
    tracker.update(1, 0, 1, v, {0,0}, {0,0}, 8300, cfg);
    check(v[0].motion == "unknown", "invalid axis");
    ReelMotionTracker slow;
    for (int i = 0; i < 12; ++i) {
        v = {box(100 + 2*i)};
        slow.update(1,0,1,v,{0,100},{1000,100},100+i*100,cfg);
    }
    check(v[0].motion == "forward", "slow movement accumulates net displacement");
    ReelMotionTracker multi;
    for (int i = 0; i < 3; ++i) {
        v = i % 2 ? std::vector<ReelRect>{box(500-10*i),box(100+10*i)}
                  : std::vector<ReelRect>{box(100+10*i),box(500-10*i)};
        multi.update(3,0,1,v,{0,100},{1000,100},100+i*100,cfg);
    }
    check(v[0].motion == "forward" && v[1].motion == "reverse", "multiple reordered coils");
    v.clear(); multi.update(3,0,1,v,{0,100},{1000,100},500,cfg);
    v = {box(130), box(470)};
    multi.update(3,0,1,v,{0,100},{1000,100},700,cfg);
    check(v[0].motion == "unknown", "missing observation restarts evidence");
    ReelMotionTracker vertical;
    for (int i = 0; i < 3; ++i) {
        v = {box(100,100-10*i)};
        vertical.update(1,0,1,v,{100,1000},{100,0},100+i*100,cfg);
    }
    check(v[0].motion == "forward", "vertical negative axis");
    ReelMotionTracker lateral;
    for (int i = 0; i < 4; ++i) {
        v = {box(100,100+20*i)};
        lateral.update(1,0,1,v,{0,100},{1000,100},100+i*500,cfg);
    }
    check(v[0].motion == "unknown", "lateral movement is not stopped or axial motion");
    std::cout << "motion_test failures=" << failures << '\n';
    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
