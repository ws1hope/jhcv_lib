# ========== 第三方库 ==========
set(THIRD_PARTY_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/third_party/httplib.cc
)

add_library(third_party_lib STATIC ${THIRD_PARTY_SOURCES})

target_include_directories(third_party_lib PUBLIC
    ${CMAKE_CURRENT_LIST_DIR}/third_party
)

target_compile_definitions(third_party_lib PUBLIC)

if(MSVC)
    set_property(TARGET third_party_lib PROPERTY
        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

if(WIN32)
    target_link_libraries(third_party_lib PUBLIC ws2_32)
endif()

set_target_properties(third_party_lib PROPERTIES
    ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib
)

# ========== 源文件列表 ==========
# cv_infer 模块
set(CV_INFER_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/cv_infer/yolo_inference.cpp
    ${CMAKE_CURRENT_LIST_DIR}/cv_infer/cls_inference.cpp
    ${CMAKE_CURRENT_LIST_DIR}/cv_infer/ocr_inference.cpp
    ${CMAKE_CURRENT_LIST_DIR}/cv_infer/cvHelp.cpp
    ${CMAKE_CURRENT_LIST_DIR}/cv_infer/penma_rec_inference.cpp
)

# ai_platform 模块 - utils
set(AI_PLATFORM_UTILS_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/ai_platform/jhdeepcore_utils/config_loader.cpp
    ${CMAKE_CURRENT_LIST_DIR}/ai_platform/jhdeepcore_utils/device_utils.cpp
)

# ai_platform 模块 - inference
set(AI_PLATFORM_INFERENCE_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/ai_platform/jhdeepcore_inference/base_inference.cpp
    ${CMAKE_CURRENT_LIST_DIR}/ai_platform/jhdeepcore_inference/onnx_inference.cpp
    ${CMAKE_CURRENT_LIST_DIR}/ai_platform/jhdeepcore_inference/inference_factory.cpp
)

# ai_platform 模块 - 业务层
set(AI_PLATFORM_CLASSIFY_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/ai_platform/jhdeepcore_classify/classifier.cpp
)

set(AI_PLATFORM_DETECT_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/ai_platform/jhdeepcore_detect/detector.cpp
)

set(AI_PLATFORM_SEGMENT_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/ai_platform/jhdeepcore_segment/segmenter.cpp
)

set(AI_PLATFORM_INSTANCE_SEGMENT_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/ai_platform/jhdeepcore_instance_segment/instance_segmenter.cpp
)

set(AI_PLATFORM_OCR_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/ai_platform/jhdeepcore_ocr/ocr_recognizer.cpp
)

set(AI_PLATFORM_TRACKER_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/mtracker/tracker.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mtracker/cross_camera_tracker.cpp
)

# 对外接口
set(AI_PLATFORM_MAIN_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/ai_platform/JHDeepCore.cpp
)

# nisco_project 模块
set(NISCO_PROJECT_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/nisco_project/dabang_jiguang/dabang_jiguang_service.cpp
    ${CMAKE_CURRENT_LIST_DIR}/nisco_project/tiebiao/tiebiao_pipeline.cpp
    ${CMAKE_CURRENT_LIST_DIR}/nisco_project/tiebiao/tiebiao_service.cpp
    ${CMAKE_CURRENT_LIST_DIR}/nisco_project/dispatch/dispatch_service.cpp
    ${CMAKE_CURRENT_LIST_DIR}/nisco_project/zbhc/zbhc_pipeline.cpp
    ${CMAKE_CURRENT_LIST_DIR}/nisco_project/zbhc/zbhc_service.cpp
    ${CMAKE_CURRENT_LIST_DIR}/nisco_project/luqian/luqian_pipeline.cpp
    ${CMAKE_CURRENT_LIST_DIR}/nisco_project/luqian/luqian_service.cpp
    ${CMAKE_CURRENT_LIST_DIR}/nisco_project/zbsltj/zbsltj_pipeline.cpp
    ${CMAKE_CURRENT_LIST_DIR}/nisco_project/zbsltj/zbsltj_service.cpp
    ${CMAKE_CURRENT_LIST_DIR}/nisco_project/gx_jingzheng/gx_jingzheng_pipeline.cpp
    ${CMAKE_CURRENT_LIST_DIR}/nisco_project/gx_jingzheng/gx_jingzheng_service.cpp
    ${CMAKE_CURRENT_LIST_DIR}/nisco_project/fujian/fujian_pipeline.cpp
    ${CMAKE_CURRENT_LIST_DIR}/nisco_project/fujian/fujian_service.cpp
    ${CMAKE_CURRENT_LIST_DIR}/nisco_project/tedai_juanqu/reel_infer.cpp
    ${CMAKE_CURRENT_LIST_DIR}/nisco_project/tedai_juanqu/reel_rules.cpp
    ${CMAKE_CURRENT_LIST_DIR}/nisco_project/tedai_juanqu/reel_debug_logger.cpp
    ${CMAKE_CURRENT_LIST_DIR}/nisco_project/tedai_juanqu/reel_region_tracker.cpp
    ${CMAKE_CURRENT_LIST_DIR}/nisco_project/tedai_juanqu/reel_track_pipeline.cpp
    ${CMAKE_CURRENT_LIST_DIR}/nisco_project/tedai_juanqu/tedai_juanqu_pipeline.cpp
    ${CMAKE_CURRENT_LIST_DIR}/nisco_project/tedai_juanqu/tedai_juanqu_service.cpp
    ${CMAKE_CURRENT_LIST_DIR}/nisco_project/section_angle/section_angle_geometry.cpp
    ${CMAKE_CURRENT_LIST_DIR}/nisco_project/section_angle/section_angle_checker.cpp
)

# jiuyang 模块 - 语义分割业务封装
set(JIUYANG_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/jiuyang/billet_bend_detector.cpp
    ${CMAKE_CURRENT_LIST_DIR}/jiuyang/jiuyang_pipeline.cpp
)

# jiuyang/feigangcao 模块 - 定位+分类识别服务
set(FEIGANGCAO_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/jiuyang/feigangcao/feigangcao_pipeline.cpp
    ${CMAKE_CURRENT_LIST_DIR}/jiuyang/feigangcao/feigangcao_service.cpp
)

# jiuyang/ocr_tf_wg 模块 - 喷号 OCR、脱方检测与弯钢检测
set(OCR_TF_WG_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/jiuyang/ocr_tf_wg/ocr_tf_wg_pipeline.cpp
    ${CMAKE_CURRENT_LIST_DIR}/jiuyang/ocr_tf_wg/ocr_tf_wg_service.cpp
    ${CMAKE_CURRENT_LIST_DIR}/jiuyang/ocr_tf_wg/wangang_detector.cpp
)

# xintiangang 模块 - luqian(原 xintiangang) 目标检测+OCR 识别服务
set(XINTIANGANG_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/xintiangang/luqian/xintiangang_pipeline.cpp
    ${CMAKE_CURRENT_LIST_DIR}/xintiangang/luqian/xintiangang_service.cpp
)

# guokuache 模块 - 双目标检测(最左框)+Z型排序 OCR 识别服务
set(GUOKUACHE_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/xintiangang/guokuache/guokuache_pipeline.cpp
    ${CMAKE_CURRENT_LIST_DIR}/xintiangang/guokuache/guokuache_service.cpp
)

# tiangangfujian 模块 - 断面定位+字符实例分割矫正+方向分类+OCR 识别服务
set(TIANGANGFUJIAN_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/xintiangang/tiangangfujian/tiangangfujian_pipeline.cpp
    ${CMAKE_CURRENT_LIST_DIR}/xintiangang/tiangangfujian/tiangangfujian_service.cpp
)

# huaxin 模块 - 双目标检测(最左框)铸坯端面识别服务
set(HUAXIN_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/huaxin/huaxin_pipeline.cpp
    ${CMAKE_CURRENT_LIST_DIR}/huaxin/huaxin_service.cpp
)

# utils 模块
set(UTILS_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/utils/file_utils.cpp
    ${CMAKE_CURRENT_LIST_DIR}/utils/infer_utils.cpp
    ${CMAKE_CURRENT_LIST_DIR}/utils/image_utils.cpp
)

# cv_homography 模块
set(CV_HOMOGRAPHY_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/cv_homography/homography.cpp
)

# mtracker 模块
set(MTRACKER_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/mtracker/mtracking/object_types.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mtracker/Tracker/BaseTracker.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mtracker/Tracker/track.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mtracker/Tracker/Kalman.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mtracker/Tracker/TrackerSettings.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mtracker/Tracker/ShortPathCalculator.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mtracker/Tracker/HungarianAlg/HungarianAlg.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mtracker/Tracker/LAPJV_algorithm/lap.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mtracker/Tracker/byte_track/BYTETracker.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mtracker/Tracker/byte_track/KalmanFilter.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mtracker/Tracker/byte_track/lapjv.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mtracker/Tracker/byte_track/STrack.cpp
    ${CMAKE_CURRENT_LIST_DIR}/mtracker/thirdparty_ini/ini.c
    ${CMAKE_CURRENT_LIST_DIR}/mtracker/thirdparty_ini/INIReader.cpp
)

# 所有源文件
set(ALL_SOURCES
    ${CV_INFER_SOURCES}
    ${AI_PLATFORM_UTILS_SOURCES}
    ${AI_PLATFORM_INFERENCE_SOURCES}
    ${AI_PLATFORM_CLASSIFY_SOURCES}
    ${AI_PLATFORM_DETECT_SOURCES}
    ${AI_PLATFORM_SEGMENT_SOURCES}
    ${AI_PLATFORM_INSTANCE_SEGMENT_SOURCES}
    ${AI_PLATFORM_OCR_SOURCES}
    ${AI_PLATFORM_TRACKER_SOURCES}
    ${AI_PLATFORM_MAIN_SOURCES}
    ${NISCO_PROJECT_SOURCES}
    ${JIUYANG_SOURCES}
    ${FEIGANGCAO_SOURCES}
    ${OCR_TF_WG_SOURCES}
    ${XINTIANGANG_SOURCES}
    ${GUOKUACHE_SOURCES}
    ${TIANGANGFUJIAN_SOURCES}
    ${HUAXIN_SOURCES}
    ${UTILS_SOURCES}
    ${CV_HOMOGRAPHY_SOURCES}
    ${MTRACKER_SOURCES}
)

# ========== 构建统一静态库 jhcv_lib ==========
add_library(jhcv_lib STATIC ${ALL_SOURCES})

target_include_directories(jhcv_lib PUBLIC
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/cv_infer
    ${CMAKE_CURRENT_SOURCE_DIR}/ai_platform
    ${CMAKE_CURRENT_SOURCE_DIR}/ai_platform/jhdeepcore_utils
    ${CMAKE_CURRENT_SOURCE_DIR}/ai_platform/jhdeepcore_inference
    ${CMAKE_CURRENT_SOURCE_DIR}/ai_platform/jhdeepcore_classify
    ${CMAKE_CURRENT_SOURCE_DIR}/ai_platform/jhdeepcore_detect
    ${CMAKE_CURRENT_SOURCE_DIR}/ai_platform/jhdeepcore_segment
    ${CMAKE_CURRENT_SOURCE_DIR}/ai_platform/jhdeepcore_instance_segment
    ${CMAKE_CURRENT_SOURCE_DIR}/ai_platform/jhdeepcore_ocr
    ${CMAKE_CURRENT_SOURCE_DIR}/nisco_project
    ${CMAKE_CURRENT_SOURCE_DIR}/nisco_project/dabang_jiguang
    ${CMAKE_CURRENT_SOURCE_DIR}/nisco_project/tiebiao
    ${CMAKE_CURRENT_SOURCE_DIR}/nisco_project/dispatch
    ${CMAKE_CURRENT_SOURCE_DIR}/nisco_project/zbhc
    ${CMAKE_CURRENT_SOURCE_DIR}/nisco_project/luqian
    ${CMAKE_CURRENT_SOURCE_DIR}/nisco_project/zbsltj
    ${CMAKE_CURRENT_SOURCE_DIR}/nisco_project/gx_jingzheng
    ${CMAKE_CURRENT_SOURCE_DIR}/nisco_project/fujian
    ${CMAKE_CURRENT_SOURCE_DIR}/nisco_project/tedai_juanqu
    ${CMAKE_CURRENT_SOURCE_DIR}/nisco_project/section_angle
    ${CMAKE_CURRENT_SOURCE_DIR}/jiuyang
    ${CMAKE_CURRENT_SOURCE_DIR}/jiuyang/feigangcao
    ${CMAKE_CURRENT_SOURCE_DIR}/jiuyang/ocr_tf_wg
    ${CMAKE_CURRENT_SOURCE_DIR}/xintiangang
    ${CMAKE_CURRENT_SOURCE_DIR}/xintiangang/luqian
    ${CMAKE_CURRENT_SOURCE_DIR}/xintiangang/guokuache
    ${CMAKE_CURRENT_SOURCE_DIR}/xintiangang/tiangangfujian
    ${CMAKE_CURRENT_SOURCE_DIR}/huaxin
    ${CMAKE_CURRENT_SOURCE_DIR}/utils
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party
    ${CMAKE_CURRENT_SOURCE_DIR}/cv_homography
    ${CMAKE_CURRENT_SOURCE_DIR}/mtracker/Tracker
    ${CMAKE_CURRENT_SOURCE_DIR}/mtracker/mtracking
    ${CMAKE_CURRENT_SOURCE_DIR}/mtracker/Circular_Code
    ${CMAKE_CURRENT_SOURCE_DIR}/mtracker/thirdparty_ini
    ${CMAKE_CURRENT_SOURCE_DIR}/mtracker
    ${INCLUDE_DIRS}
)

target_compile_definitions(jhcv_lib PRIVATE
    USE_ONNXRUNTIME
    YAMLCPP_FOUND
    ONNXRUNTIME_FOUND
    YAML_CPP_STATIC_DEFINE
)

if(ENABLE_CUDA)
    target_compile_definitions(jhcv_lib PRIVATE USE_CUDA)
endif()

if(MSVC)
    set_property(TARGET jhcv_lib PROPERTY
        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    set_source_files_properties(
        ${AI_PLATFORM_UTILS_SOURCES}
        ${AI_PLATFORM_INFERENCE_SOURCES}
        ${AI_PLATFORM_CLASSIFY_SOURCES}
        ${AI_PLATFORM_DETECT_SOURCES}
        ${AI_PLATFORM_SEGMENT_SOURCES}
        ${AI_PLATFORM_INSTANCE_SEGMENT_SOURCES}
        ${AI_PLATFORM_OCR_SOURCES}
        ${AI_PLATFORM_MAIN_SOURCES}
        ${NISCO_PROJECT_SOURCES}
        ${JIUYANG_SOURCES}
        ${FEIGANGCAO_SOURCES}
        ${OCR_TF_WG_SOURCES}
        ${XINTIANGANG_SOURCES}
        ${GUOKUACHE_SOURCES}
        ${TIANGANGFUJIAN_SOURCES}
        ${HUAXIN_SOURCES}
        ${UTILS_SOURCES}
        ${CV_HOMOGRAPHY_SOURCES}
        PROPERTIES COMPILE_FLAGS "/utf-8"
    )
endif()

target_link_libraries(jhcv_lib PUBLIC
    ${OpenCV_LIBS}
    ${ONNX_CPU_LIBS}
    third_party_lib
)

if(WIN32)
    target_link_libraries(jhcv_lib PUBLIC ${YAML_CPP_ROOT}/lib/yaml-cpp.lib)
elseif(APPLE)
    target_link_libraries(jhcv_lib PUBLIC ${YAML_CPP_ROOT}/lib/libyaml-cpp.dylib)
else()
    target_link_libraries(jhcv_lib PUBLIC yaml-cpp)
endif()

if(ENABLE_CUDA)
    target_link_libraries(jhcv_lib PUBLIC ${ONNX_GPU_LIBS})
endif()

target_link_directories(jhcv_lib PRIVATE
    ${YAML_CPP_LIB_DIR}
)

set_target_properties(jhcv_lib PROPERTIES
    ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

# ========== 安装规则 ==========
install(TARGETS jhcv_lib
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin
)

install(DIRECTORY ${CMAKE_SOURCE_DIR}/include/
    DESTINATION include
    FILES_MATCHING PATTERN "*.h"
)

# ========== penma_rec_dll 动态库 ==========
file(GLOB PENMA_DLL_SRC ${CMAKE_CURRENT_LIST_DIR}/cv_infer/penma_rec_dll.cpp)
file(GLOB PENMA_HEADER_FILES ${CMAKE_CURRENT_LIST_DIR}/cv_infer/*.h)

add_library(penma_rec_dll SHARED ${PENMA_DLL_SRC} ${PENMA_HEADER_FILES})

target_compile_definitions(penma_rec_dll PRIVATE PENMA_REC_DLL_EXPORTS)

set_target_properties(penma_rec_dll PROPERTIES
    PDB_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

if(WIN32)
    set_target_properties(penma_rec_dll PROPERTIES
        LINK_FLAGS "/DEF:\"${CMAKE_CURRENT_LIST_DIR}/cv_infer/penma_rec_dll.def\""
    )
endif()

if(MSVC)
    set_property(TARGET penma_rec_dll PROPERTY
        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

target_include_directories(penma_rec_dll PRIVATE ${CMAKE_CURRENT_LIST_DIR}/cv_infer)

target_link_libraries(penma_rec_dll PRIVATE jhcv_lib ${OpenCV_LIBS} ${ONNX_CPU_LIBS})

if(ENABLE_CUDA)
    target_link_libraries(penma_rec_dll PRIVATE ${ONNX_GPU_LIBS})
endif()

install(TARGETS penma_rec_dll DESTINATION bin)
install(FILES ${CMAKE_CURRENT_LIST_DIR}/cv_infer/penma_rec_dll.h DESTINATION include)

# ========== JHMVDetect.dll 动态库（特带卷曲盘卷出口跟踪，C# P/Invoke） ==========
add_library(reel_track_dll SHARED
    ${CMAKE_CURRENT_LIST_DIR}/cv_infer/reel_track_dll.cpp
    ${CMAKE_CURRENT_LIST_DIR}/cv_infer/reel_track_dll.h
)

target_compile_definitions(reel_track_dll PRIVATE REEL_TRACK_DLL_EXPORTS)

# reel_track_dll.cpp includes nisco_project / ai_platform headers containing
# non-ASCII (Chinese) comments, so it needs /utf-8 despite living in cv_infer.
if(MSVC)
    set_source_files_properties(
        ${CMAKE_CURRENT_LIST_DIR}/cv_infer/reel_track_dll.cpp
        PROPERTIES COMPILE_FLAGS "/utf-8"
    )
endif()

set_target_properties(reel_track_dll PROPERTIES
    OUTPUT_NAME "JHMVDetect"
    PDB_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

if(WIN32)
    set_target_properties(reel_track_dll PROPERTIES
        LINK_FLAGS "/DEF:\"${CMAKE_CURRENT_LIST_DIR}/cv_infer/reel_track_dll.def\""
    )
endif()

if(MSVC)
    set_property(TARGET reel_track_dll PROPERTY
        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

target_link_libraries(reel_track_dll PRIVATE jhcv_lib ${OpenCV_LIBS} ${ONNX_CPU_LIBS})

if(ENABLE_CUDA)
    target_link_libraries(reel_track_dll PRIVATE ${ONNX_GPU_LIBS})
endif()

install(TARGETS reel_track_dll DESTINATION bin)
install(FILES ${CMAKE_CURRENT_LIST_DIR}/cv_infer/reel_track_dll.h DESTINATION include)
