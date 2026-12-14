# ========== cv_infer 测试 ==========
add_executable(yolo_inference ${CMAKE_CURRENT_SOURCE_DIR}/yolo/main.cpp)
add_executable(cls_inference ${CMAKE_CURRENT_SOURCE_DIR}/cls/main.cpp)
add_executable(ocr_inference ${CMAKE_CURRENT_SOURCE_DIR}/ocr/main.cpp)
add_executable(penma_rec ${CMAKE_CURRENT_SOURCE_DIR}/penma_rec/main.cpp)

add_executable(penma_rec_dll_test ${CMAKE_CURRENT_SOURCE_DIR}/penma_rec_dll/main.cpp)

# ========== ai_platform 测试 ==========
add_executable(jhdeepcore_cls_test ${CMAKE_CURRENT_SOURCE_DIR}/jhdeepcore_classify/main.cpp)
add_executable(jhdeepcore_det_test ${CMAKE_CURRENT_SOURCE_DIR}/jhdeepcore_detect/main.cpp)
add_executable(jhdeepcore_seg_test ${CMAKE_CURRENT_SOURCE_DIR}/jhdeepcore_segment/main.cpp)
add_executable(jhdeepcore_seg_angle_test ${CMAKE_CURRENT_SOURCE_DIR}/jhdeepcore_segment/seg_angle_test.cpp)
add_executable(jhdeepcore_iseg_test ${CMAKE_CURRENT_SOURCE_DIR}/jhdeepcore_instance_segment/main.cpp)
add_executable(jhdeepcore_ocr_test ${CMAKE_CURRENT_SOURCE_DIR}/jhdeepcore_ocr/main.cpp)
add_executable(jhdeepcore_tracker_test ${CMAKE_CURRENT_SOURCE_DIR}/jhdeepcore_tracker/main.cpp)
add_executable(jhdeepcore_video_track_test ${CMAKE_CURRENT_SOURCE_DIR}/jhdeepcore_video_track/main.cpp)
add_executable(video_to_dataset_test ${CMAKE_CURRENT_SOURCE_DIR}/video_to_dataset/main.cpp)
add_executable(cross_camera_track_test ${CMAKE_CURRENT_SOURCE_DIR}/cross_camera_track/main.cpp)
add_executable(five_camera_track_test ${CMAKE_CURRENT_SOURCE_DIR}/cross_camera_track/five_camera_track.cpp)
add_executable(cross_camera_tracker_test ${CMAKE_CURRENT_SOURCE_DIR}/cross_camera_tracker/main.cpp)

# ========== 大棒激光 HTTP 服务 ==========
add_executable(dabang_jiguang ${CMAKE_CURRENT_SOURCE_DIR}/dabang_jiguang/main.cpp)

# ========== 贴标 OCR HTTP 服务 ==========
add_executable(tiebiao ${CMAKE_CURRENT_SOURCE_DIR}/tiebiao/main.cpp)

# ========== 调度服务 ==========
add_executable(dispatch ${CMAKE_CURRENT_SOURCE_DIR}/dispatch/main.cpp)

# ========== ZBHC 服务 ==========
add_executable(zbhc ${CMAKE_CURRENT_SOURCE_DIR}/zbhc/main.cpp)

# ========== Luqian 字符识别服务 ==========
add_executable(luqian ${CMAKE_CURRENT_SOURCE_DIR}/luqian/main.cpp)

# ========== Xintiangang 目标检测+OCR 服务 ==========
add_executable(xintiangang ${CMAKE_CURRENT_SOURCE_DIR}/xintiangang/main.cpp)

# ========== Huaxin 双目标检测(最左框)铸坯端面识别服务 ==========
add_executable(huaxin ${CMAKE_CURRENT_SOURCE_DIR}/huaxin/main.cpp)

# ========== Guokuache 双目标检测(最左框)+Z型排序 OCR 服务 ==========
add_executable(guokuache ${CMAKE_CURRENT_SOURCE_DIR}/guokuache/main.cpp)

# ========== Tiangangfujian 断面定位+字符分割矫正+方向分类+OCR 服务 ==========
add_executable(tiangangfujian ${CMAKE_CURRENT_SOURCE_DIR}/tiangangfujian/main.cpp)

# ========== ZBSLTJ 喷码识别服务 ==========
add_executable(zbsltj ${CMAKE_CURRENT_SOURCE_DIR}/zbsltj/main.cpp)

# ========== gx_jingzheng 服务 ==========
add_executable(gx_jingzheng ${CMAKE_CURRENT_SOURCE_DIR}/gx_jingzheng/main.cpp)

# ========== Fujian 多工位 ROI 实例分割+OCR 服务 ==========
add_executable(fujian ${CMAKE_CURRENT_SOURCE_DIR}/fujian/main.cpp)

# ========== Tedai Juanqu 多相机盘卷定位服务 ==========
add_executable(tedai_juanqu ${CMAKE_CURRENT_SOURCE_DIR}/tedai_juanqu/main.cpp)
add_executable(motion_test ${CMAKE_CURRENT_SOURCE_DIR}/tedai_juanqu/motion_test.cpp)
add_executable(enter_event_test ${CMAKE_CURRENT_SOURCE_DIR}/tedai_juanqu/enter_event_test.cpp)

# ========== 单应矩阵测试 ==========
add_executable(homography_test ${CMAKE_CURRENT_SOURCE_DIR}/homography/main.cpp)

# ========== 九阳语义分割测试 ==========
add_executable(jiuyang ${CMAKE_CURRENT_SOURCE_DIR}/jiuyang/main.cpp)
add_executable(jiuyang_bend_test ${CMAKE_CURRENT_SOURCE_DIR}/jiuyang/bend_detector_test.cpp)

# ========== 废钢槽 定位+分类识别服务 ==========
add_executable(feigangcao ${CMAKE_CURRENT_SOURCE_DIR}/feigangcao/main.cpp)

# ========== 九阳 喷号OCR/脱方/弯钢 识别服务 ==========
add_executable(ocr_tf_wg ${CMAKE_CURRENT_SOURCE_DIR}/ocr_tf_wg/main.cpp)

# ========== 统一设置 ==========
set(TEST_TARGETS
    yolo_inference
    cls_inference
    ocr_inference
    penma_rec
    jhdeepcore_cls_test
    jhdeepcore_det_test
    jhdeepcore_seg_test
    jhdeepcore_seg_angle_test
    jhdeepcore_iseg_test
    jhdeepcore_ocr_test
    jhdeepcore_tracker_test
    jhdeepcore_video_track_test
    video_to_dataset_test
    cross_camera_track_test
    five_camera_track_test
    cross_camera_tracker_test
    dabang_jiguang
    tiebiao
    dispatch
    zbhc
    luqian
    xintiangang
    huaxin
    guokuache
    tiangangfujian
    zbsltj
    gx_jingzheng
    fujian
    tedai_juanqu
    enter_event_test
    motion_test
    homography_test
    jiuyang
    jiuyang_bend_test
    feigangcao
    ocr_tf_wg
)

foreach(TARGET ${TEST_TARGETS})
    target_link_libraries(${TARGET} PRIVATE jhcv_lib)
    if(MSVC)
        set_property(TARGET ${TARGET} PROPERTY
            MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    endif()
endforeach()

set_target_properties(${TEST_TARGETS} PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

# ========== 大棒激光 HTTP 服务 ==========
if(MSVC)
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/dabang_jiguang/main.cpp
        PROPERTIES COMPILE_FLAGS "/utf-8"
    )
endif()

# ========== 贴标 OCR HTTP 服务 ==========
if(MSVC)
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/tiebiao/main.cpp
        PROPERTIES COMPILE_FLAGS "/utf-8"
    )
endif()

# ========== 调度服务 ==========
if(MSVC)
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/dispatch/main.cpp
        PROPERTIES COMPILE_FLAGS "/utf-8"
    )
endif()

# ========== ZBHC 服务 ==========
if(MSVC)
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/zbhc/main.cpp
        PROPERTIES COMPILE_FLAGS "/utf-8"
    )
endif()

# ========== Luqian 字符识别服务 ==========
if(MSVC)
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/luqian/main.cpp
        PROPERTIES COMPILE_FLAGS "/utf-8"
    )
endif()

# ========== Xintiangang 目标检测+OCR 服务 ==========
if(MSVC)
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/xintiangang/main.cpp
        PROPERTIES COMPILE_FLAGS "/utf-8"
    )
endif()

# ========== Huaxin 双目标检测(最左框)铸坯端面识别服务 ==========
if(MSVC)
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/huaxin/main.cpp
        PROPERTIES COMPILE_FLAGS "/utf-8"
    )
endif()

# ========== Guokuache 双目标检测(最左框)+Z型排序 OCR 服务 ==========
if(MSVC)
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/guokuache/main.cpp
        PROPERTIES COMPILE_FLAGS "/utf-8"
    )
endif()

# ========== Tiangangfujian 断面定位+字符分割矫正+方向分类+OCR 服务 ==========
if(MSVC)
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/tiangangfujian/main.cpp
        PROPERTIES COMPILE_FLAGS "/utf-8"
    )
endif()

# ========== ZBSLTJ 喷码识别服务 ==========
if(MSVC)
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/zbsltj/main.cpp
        PROPERTIES COMPILE_FLAGS "/utf-8"
    )
endif()

# ========== gx_jingzheng 服务 ==========
if(MSVC)
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/gx_jingzheng/main.cpp
        PROPERTIES COMPILE_FLAGS "/utf-8"
    )
endif()

# ========== Fujian 多工位 ROI 实例分割+OCR 服务 ==========
if(MSVC)
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/fujian/main.cpp
        PROPERTIES COMPILE_FLAGS "/utf-8"
    )
endif()

# ========== Tedai Juanqu 多相机盘卷定位服务 ==========
if(MSVC)
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/tedai_juanqu/main.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/tedai_juanqu/enter_event_test.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/tedai_juanqu/motion_test.cpp
        PROPERTIES COMPILE_FLAGS "/utf-8"
    )
endif()

# ========== jiuyang 语义分割测试 ==========
if(MSVC)
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/jiuyang/main.cpp
        PROPERTIES COMPILE_FLAGS "/utf-8"
    )
endif()

# ========== 废钢槽 定位+分类识别服务 ==========
if(MSVC)
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/feigangcao/main.cpp
        PROPERTIES COMPILE_FLAGS "/utf-8"
    )
endif()

# ========== 九阳 喷号OCR/脱方/弯钢 识别服务 ==========
if(MSVC)
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/ocr_tf_wg/main.cpp
        PROPERTIES COMPILE_FLAGS "/utf-8"
    )
endif()

# ========== jhdeepcore_video_track 测试 ==========
if(MSVC)
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/jhdeepcore_video_track/main.cpp
        PROPERTIES COMPILE_FLAGS "/utf-8"
    )
endif()

# ========== five_camera_track 测试 ==========
target_include_directories(five_camera_track_test PRIVATE ${CMAKE_SOURCE_DIR}/src/third_party)
if(MSVC)
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/cross_camera_track/five_camera_track.cpp
        PROPERTIES COMPILE_FLAGS "/utf-8"
    )
endif()

# ========== video_to_dataset 测试 ==========
target_include_directories(video_to_dataset_test PRIVATE ${CMAKE_SOURCE_DIR}/src/third_party)
if(MSVC)
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/video_to_dataset/main.cpp
        PROPERTIES COMPILE_FLAGS "/utf-8"
    )
endif()

# ========== penma_rec_dll 测试（链接动态库） ==========
target_include_directories(penma_rec_dll_test PRIVATE ${CMAKE_SOURCE_DIR}/src/cv_infer)
target_link_libraries(penma_rec_dll_test PRIVATE penma_rec_dll)
if(MSVC)
    set_property(TARGET penma_rec_dll_test PROPERTY
        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()
set_target_properties(penma_rec_dll_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

# ========== reel_track_dll 测试（特带卷曲盘卷出口跟踪 DLL） ==========
add_executable(reel_track_dll_test ${CMAKE_CURRENT_SOURCE_DIR}/tedai_juanqu/dll_test.cpp)
target_include_directories(reel_track_dll_test PRIVATE ${CMAKE_SOURCE_DIR}/src/cv_infer)
target_link_libraries(reel_track_dll_test PRIVATE reel_track_dll ${OpenCV_LIBS})
if(MSVC)
    set_property(TARGET reel_track_dll_test PROPERTY
        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    set_source_files_properties(
        ${CMAKE_CURRENT_SOURCE_DIR}/tedai_juanqu/dll_test.cpp
        PROPERTIES COMPILE_FLAGS "/utf-8"
    )
endif()
set_target_properties(reel_track_dll_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)
