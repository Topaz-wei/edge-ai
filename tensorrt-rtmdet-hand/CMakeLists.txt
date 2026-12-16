# RTMDet模型专用预后处理与离线入口，复用公共Builder和Runner。
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)
add_library(rtmdet_reference STATIC src/reference.cpp)
target_compile_features(rtmdet_reference PUBLIC cxx_std_17)
target_include_directories(rtmdet_reference PUBLIC include ${OpenCV_INCLUDE_DIRS})
target_link_libraries(rtmdet_reference PUBLIC ${OpenCV_LIBS})
add_executable(rtmdet_offline apps/offline.cpp)
target_link_libraries(rtmdet_offline PRIVATE rtmdet_reference edge_trt_builder edge_trt_runtime)
add_executable(rtmdet_reference_test tests/test_reference.cpp)
target_link_libraries(rtmdet_reference_test PRIVATE rtmdet_reference)
add_test(NAME rtmdet_reference COMMAND rtmdet_reference_test)

# INT8专用入口不改变原离线验证可执行文件，缓存与数据策略留在本模块。
find_package(OpenSSL REQUIRED COMPONENTS Crypto)
add_library(rtmdet_calibrator STATIC src/calibrator.cpp)
target_include_directories(rtmdet_calibrator PUBLIC include ${OpenCV_INCLUDE_DIRS})
target_link_libraries(rtmdet_calibrator PUBLIC edge_trt_builder edge_trt_runtime ${OpenCV_LIBS} OpenSSL::Crypto)
add_executable(rtmdet_int8 apps/build_int8.cpp)
target_link_libraries(rtmdet_int8 PRIVATE rtmdet_calibrator)

# 中间Activation诊断入口，正式构建和验证入口保持不变。
add_executable(rtmdet_probe apps/activation_probe.cpp)
target_link_libraries(rtmdet_probe PRIVATE rtmdet_calibrator)

# MinMax 对照入口复用校准数据供给，不覆盖历史 Entropy 可执行文件。
add_executable(rtmdet_minmax apps/build_minmax.cpp)
target_link_libraries(rtmdet_minmax PRIVATE rtmdet_calibrator)

# D1/D2范围干预：通过公共Builder回调应用模型侧范围，不改历史构建入口。
add_executable(rtmdet_range_intervention apps/build_range_intervention.cpp)
target_link_libraries(rtmdet_range_intervention PRIVATE rtmdet_calibrator)

# 模块级高精度回退实验，独立输出并审计层约束。
add_executable(rtmdet_selective_fp16 apps/build_selective_fp16.cpp)
target_link_libraries(rtmdet_selective_fp16 PRIVATE rtmdet_calibrator)
