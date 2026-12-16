cmake_minimum_required(VERSION 3.18)
project(edge_ai LANGUAGES CXX)
include(CTest)
option(EDGE_BUILD_YOLO "Build YOLO tools and adapter" ON)
option(EDGE_BUILD_RESNET "Build ResNet tools" OFF)
option(EDGE_BUILD_VIDEO "Build the config-driven video application" ON)
if(EDGE_BUILD_VIDEO AND NOT EDGE_BUILD_YOLO)
    message(FATAL_ERROR "EDGE_BUILD_VIDEO currently requires EDGE_BUILD_YOLO; no other image adapter is registered")
endif()
add_subdirectory(trt-runtime)
if(EDGE_BUILD_YOLO)
    set(YOLO_BUILD_VIDEO ${EDGE_BUILD_VIDEO} CACHE BOOL "Build video" FORCE)
    if(EDGE_BUILD_VIDEO AND DEFINED YOLO_BUILD_CUDA_PIPELINE AND NOT YOLO_BUILD_CUDA_PIPELINE)
        message(FATAL_ERROR "Video requires YOLO_BUILD_CUDA_PIPELINE")
    endif()
    add_subdirectory(tensorrt-yolo)
endif()
if(EDGE_BUILD_RESNET)
    add_subdirectory(tensorrt-resnet)
endif()

option(EDGE_BUILD_RTMPOSE "Build RTMPose-Hand offline verification" OFF)
if(EDGE_BUILD_RTMPOSE)
    add_subdirectory(tensorrt-rtmpose-hand)
endif()

option(EDGE_BUILD_RTMDET "Build RTMDet-Hand offline verification" OFF)
if(EDGE_BUILD_RTMDET)
    if(NOT TARGET edge_trt_builder)
        message(FATAL_ERROR "RTMDet requires EDGE_TRT_BUILD_BUILDER=ON")
    endif()
    add_subdirectory(tensorrt-rtmdet-hand)
endif()

# H5 离线联调只组合三个已有模型，避免让通用视频核心依赖业务几何。
if(EDGE_BUILD_YOLO AND EDGE_BUILD_RTMDET AND EDGE_BUILD_RTMPOSE)
    add_executable(
        edge_hand_pose
        video-pipeline/apps/hand_pose.cpp
        tensorrt-yolo/apps/yolo_preprocess.cpp
        tensorrt-yolo/apps/postprocess_raw.cpp
    )
    target_compile_definitions(edge_hand_pose PRIVATE YOLO_NO_MAIN)
    target_link_libraries(edge_hand_pose PRIVATE trt_runner rtmdet_reference rtmpose_reference)
endif()
