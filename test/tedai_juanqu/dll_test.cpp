// reel_track_dll 冒烟测试：Init -> Detect_2 连续两帧（第二帧回喂第一帧输出）
// -> MV_SDK_Free -> Destroy。验证 ABI 结构体布局与内存释放路径。
// 用法: reel_track_dll_test <image.jpg>（模型 panjuan_best_location.onnx
// 需在当前目录）

#include "reel_track_dll.h"

#include <opencv2/opencv.hpp>

#include <cstdio>
#include <cstring>
#include <set>

typedef unsigned char byte;

int main(int argc, char *argv[])
{
    const char *image_path = argc > 1 ? argv[1] : "test.jpg";

    int ret = MV_SDK_ReelExportTargetTrack_Init(0, 5000, 0, 5000);
    printf("Init ret=%d\n", ret);

    cv::Mat img = cv::imread(image_path);
    if (img.empty() || img.channels() != 3) {
        char err[256] = {0};
        MV_SDK_GetLastError(err, sizeof(err));
        printf("[ERROR] cannot read 3-channel image %s (last error: %s)\n",
               image_path, err);
        MV_SDK_ReelExportTargetTrack_Destroy();
        return 1;
    }
    printf("image: %dx%d x%d\n", img.cols, img.rows, img.channels());

    InputParamsReelExportTargetTrack in;
    memset(&in, 0, sizeof(in));
    in.isReversal = 1;
    in.set_station_one_fengang_line = 300;
    in.set_station_two_fengang_line = 600;
    in.set_leave_fengang_line = 900;
    in.previous_frame_leave_near_fengang_line_right = 5000;
    in.set_detect_deviation_pixel_value = 7;
    in.set_reel_width_thresh = 80;
    in.set_reel_height_thresh = 50;

    OutputResultReelExportTargetTrack out;
    memset(&out, 0, sizeof(out));

    printf("sizeof(reelBoxMatch)=%zu\n", sizeof(reelBoxMatch));
    printf("sizeof(InputParams)=%zu\n", sizeof(InputParamsReelExportTargetTrack));
    printf("sizeof(OutputResult)=%zu\n", sizeof(OutputResultReelExportTargetTrack));
    printf("sizeof(ReelPositionEvent)=%zu (expect 48)\n",
           sizeof(ReelPositionEvent));

    std::set<long long> prev_position_ids;
    bool position_continuity_ok = true;

    for (int frame = 0; frame < 2; frame++) {
        // 注意：Detect_2 会在 3 通道输入缓冲区上原地绘制（旧行为），
        // 每帧用原始图的副本
        cv::Mat input = img.clone();

        byte *result = MV_SDK_ReelExportTargetTrack_Detect_2(
            input.data, input.cols, input.rows, input.channels(), in, &out);

        char err[256] = {0};
        MV_SDK_GetLastError(err, sizeof(err));
        printf("frame %d: result=%p last_error='%s'\n", frame, (void *)result, err);
        char reel_id[64] = {0};
        int reel_id_len = MV_SDK_GetLastReelId(reel_id, sizeof(reel_id));
        printf("  last_reel_id='%s' (len=%d) value=%lld\n", reel_id, reel_id_len,
               MV_SDK_GetLastReelIdValue());
        printf("  exist=%d leave=%d near_line_right=%d leave_station=%d "
               "back=%d out1=%d out2=%d alarm1=%d alarm2=%d\n",
               out.exist_region_current_frame_boxCount,
               out.leave_region_current_frame_boxCount,
               out.current_frame_leave_near_fengang_line_right,
               out.current_frame_leave_station_number,
               out.panjuan_back_state,
               out.station_one_panjuan_out_state,
               out.station_two_panjuan_out_state,
               out.station_one_alarm_trigger,
               out.station_two_alarm_trigger);
        for (int i = 0; i < out.exist_region_current_frame_boxCount; i++) {
            printf("  exist[%d]: station=%d center=(%d,%d) size=%dx%d order=%d\n", i,
                   out.boxs_exist_region_current[i].station_number,
                   out.boxs_exist_region_current[i].x,
                   out.boxs_exist_region_current[i].y,
                   out.boxs_exist_region_current[i].width,
                   out.boxs_exist_region_current[i].height,
                   out.boxs_exist_region_current[i].order_number);
        }
        for (int i = 0; i < out.leave_region_current_frame_boxCount; i++) {
            printf("  leave[%d]: station=%d center=(%d,%d) size=%dx%d order=%d\n", i,
                   out.boxs_leave_region_current[i].station_number,
                   out.boxs_leave_region_current[i].x,
                   out.boxs_leave_region_current[i].y,
                   out.boxs_leave_region_current[i].width,
                   out.boxs_leave_region_current[i].height,
                   out.boxs_leave_region_current[i].order_number);
        }

        ReelBirthEvent birth_evt;
        while (MV_SDK_PopReelBirthEvent(&birth_evt) == 1) {
            printf("  birth_event: reel_id=%lld order=%d station=%d "
                   "center=(%d,%d) size=%dx%d time_ms=%lld\n",
                   birth_evt.reel_id, birth_evt.order_number,
                   birth_evt.station_number, birth_evt.x, birth_evt.y,
                   birth_evt.width, birth_evt.height, birth_evt.birth_time_ms);
        }

        ReelLeaveEvent leave_evt;
        while (MV_SDK_PopReelLeaveEvent(&leave_evt) == 1) {
            printf("  leave_event: reel_id=%lld station=%d center=(%d,%d) "
                   "size=%dx%d time_ms=%lld\n",
                   leave_evt.reel_id, leave_evt.station_number, leave_evt.x,
                   leave_evt.y, leave_evt.width, leave_evt.height,
                   leave_evt.leave_time_ms);
        }

        // Per-frame position snapshot: every entry must keep the reel_id it
        // was born with (number inheritance across frames).
        ReelPositionEvent positions[32];
        int pos_count = MV_SDK_GetReelPositions(positions, 32);
        printf("  positions=%d\n", pos_count);
        std::set<long long> current_ids;
        for (int i = 0; i < pos_count; i++) {
            const ReelPositionEvent &p = positions[i];
            printf("  position[%d]: reel_id=%lld order=%d station=%d "
                   "region=%d center=(%d,%d) size=%dx%d time_ms=%lld\n",
                   i, p.reel_id, p.order_number, p.station_number, p.region,
                   p.x, p.y, p.width, p.height, p.time_ms);
            current_ids.insert(p.reel_id);
            if (!prev_position_ids.empty() &&
                prev_position_ids.find(p.reel_id) == prev_position_ids.end()) {
                position_continuity_ok = false;
                printf("  [WARN] reel_id=%lld appeared without a prior birth\n",
                       p.reel_id);
            }
        }
        prev_position_ids = current_ids;

        if (result != NULL) {
            // 保存带标注的结果图，便于直接检查框/工位/盘卷号码的绘制效果。
            if (out.width > 0 && out.height > 0 && out.channels == 3) {
                cv::Mat annotated(out.height, out.width, CV_8UC3, result);
                char out_name[64];
                snprintf(out_name, sizeof(out_name), "dll_test_out_%d.jpg", frame);
                cv::imwrite(out_name, annotated);
                printf("  annotated image saved: %s\n", out_name);
            }
            MV_SDK_Free(result);
        } else {
            printf("[ERROR] Detect_2 returned NULL, abort\n");
            break;
        }

        // 第二帧：把第一帧输出回喂为输入（模拟 C# 的跨帧跟踪用法）
        in.exist_region_previous_frame_boxCount = out.exist_region_current_frame_boxCount;
        in.leave_region_previous_frame_boxCount = out.leave_region_current_frame_boxCount;
        memcpy(in.boxs_exist_region_previous, out.boxs_exist_region_current,
               sizeof(out.boxs_exist_region_current));
        memcpy(in.boxs_leave_region_previous, out.boxs_leave_region_current,
               sizeof(out.boxs_leave_region_current));
        in.previous_frame_leave_near_fengang_line_right =
            out.current_frame_leave_near_fengang_line_right;
        in.previous_frame_leave_station_number =
            out.current_frame_leave_station_number;
    }

    MV_SDK_ReelExportTargetTrack_Destroy();
    char final_id[64] = {0};
    int final_len = MV_SDK_GetLastReelId(final_id, sizeof(final_id));
    printf("after Destroy: last_reel_id='%s' (len=%d)\n", final_id, final_len);
    printf("position id continuity: %s\n",
           position_continuity_ok ? "OK" : "BROKEN");
    printf("Destroy done\n");
    return position_continuity_ok ? 0 : 1;
}
