find_package(GTest CONFIG REQUIRED)

add_executable(test_ir_reconstruction
    ${CMAKE_CURRENT_LIST_DIR}/test_ir_reconstruction.cpp
)
target_include_directories(test_ir_reconstruction PRIVATE ${CMAKE_SOURCE_DIR}/coalsack/include)
target_link_libraries(test_ir_reconstruction PRIVATE GTest::gtest_main stargazer opencv_calib3d)
target_compile_features(test_ir_reconstruction PRIVATE cxx_std_20)
add_test(NAME test_ir_reconstruction COMMAND test_ir_reconstruction)

add_executable(test_config
    ${CMAKE_CURRENT_LIST_DIR}/test_config.cpp
    ${CMAKE_SOURCE_DIR}/lib/core/config.cpp
)

target_include_directories(test_config PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/lib
    ${CMAKE_SOURCE_DIR}/lib/core
)

target_link_libraries(test_config PRIVATE
    GTest::gtest
    GTest::gtest_main
    nlohmann_json::nlohmann_json
    pthread
)

target_compile_features(test_config PRIVATE cxx_std_17)

target_compile_definitions(test_config PRIVATE
    TEST_DATA_DIR="${CMAKE_SOURCE_DIR}/lib/test/data"
)

# ---------------------------------------------------------------------------
# test_dust3r_inference: Phase-1 inference verification
# ---------------------------------------------------------------------------
add_executable(test_dust3r_inference
    ${CMAKE_CURRENT_LIST_DIR}/test_dust3r_inference.cpp
)

target_include_directories(test_dust3r_inference PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/lib
    ${CMAKE_SOURCE_DIR}/lib/core
    ${CMAKE_SOURCE_DIR}/lib/dust3r
)

target_link_libraries(test_dust3r_inference PRIVATE
    GTest::gtest
    GTest::gtest_main
    stargazer_dust3r
    Ceres::ceres
    opencv_imgproc
    opencv_calib3d
    pthread
)

target_compile_definitions(test_dust3r_inference PRIVATE DUST3R_MODEL_PATH="${DUST3R_ONNX}")
target_compile_features(test_dust3r_inference PRIVATE cxx_std_20)
set_target_properties(test_dust3r_inference PROPERTIES CXX_STANDARD 20)
add_test(NAME test_dust3r_inference COMMAND test_dust3r_inference)
# Exercise CPU fallback even on GPU hosts. Running the binary directly uses the available GPU.
set_tests_properties(test_dust3r_inference PROPERTIES
    ENVIRONMENT "CUDA_VISIBLE_DEVICES=;HIP_VISIBLE_DEVICES=;ROCR_VISIBLE_DEVICES="
)

# ---------------------------------------------------------------------------
# test_dust3r_alignment: Phase-2 alignment verification
# ---------------------------------------------------------------------------
add_executable(test_dust3r_alignment
    ${CMAKE_CURRENT_LIST_DIR}/test_dust3r_alignment.cpp
)

target_include_directories(test_dust3r_alignment PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/lib
    ${CMAKE_SOURCE_DIR}/lib/core
    ${CMAKE_SOURCE_DIR}/lib/dust3r
)

target_link_libraries(test_dust3r_alignment PRIVATE
    GTest::gtest
    GTest::gtest_main
    stargazer_dust3r
    Ceres::ceres
    pthread
)

target_compile_features(test_dust3r_alignment PRIVATE cxx_std_20)
set_target_properties(test_dust3r_alignment PROPERTIES CXX_STANDARD 20)
add_test(NAME test_dust3r_alignment COMMAND test_dust3r_alignment)

# ---------------------------------------------------------------------------
# test_dust3r_calibration: Phase 3-5 unit tests (coord transform, merge, synthetic BA)
# ---------------------------------------------------------------------------
add_executable(test_dust3r_calibration
    ${CMAKE_CURRENT_LIST_DIR}/test_dust3r_calibration.cpp
)

target_include_directories(test_dust3r_calibration PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/lib
    ${CMAKE_SOURCE_DIR}/lib/core
    ${CMAKE_SOURCE_DIR}/lib/dust3r
)

target_link_libraries(test_dust3r_calibration PRIVATE
    GTest::gtest
    GTest::gtest_main
    stargazer_dust3r
    Ceres::ceres
    opencv_imgproc
    opencv_calib3d
    opencv_flann
    pthread
)

target_compile_features(test_dust3r_calibration PRIVATE cxx_std_20)
set_target_properties(test_dust3r_calibration PROPERTIES CXX_STANDARD 20)
add_test(NAME test_dust3r_calibration COMMAND test_dust3r_calibration)

# ---------------------------------------------------------------------------
# test_mast3r_inference: MASt3R preprocessing and ONNX output adapter checks
# ---------------------------------------------------------------------------
add_executable(test_mast3r_inference
    ${CMAKE_CURRENT_LIST_DIR}/test_mast3r_inference.cpp
)

target_include_directories(test_mast3r_inference PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/lib
    ${CMAKE_SOURCE_DIR}/lib/core
    ${CMAKE_SOURCE_DIR}/lib/mast3r
    ${CMAKE_SOURCE_DIR}/lib/dust3r
)

target_link_libraries(test_mast3r_inference PRIVATE
    GTest::gtest
    GTest::gtest_main
    stargazer_mast3r
    stargazer_dust3r
    opencv_imgproc
    pthread
)

target_compile_features(test_mast3r_inference PRIVATE cxx_std_20)
set_target_properties(test_mast3r_inference PROPERTIES CXX_STANDARD 20)
add_test(NAME test_mast3r_inference COMMAND test_mast3r_inference)

# ---------------------------------------------------------------------------
# test_pose_primitives: stateless multi-view pose, MLP, and MIGraphX parity tests
# ---------------------------------------------------------------------------
add_executable(test_pose_primitives
    ${CMAKE_CURRENT_LIST_DIR}/test_pose_primitives.cpp
)

target_include_directories(test_pose_primitives PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/lib
    ${CMAKE_SOURCE_DIR}/lib/core
    ${CMAKE_SOURCE_DIR}/lib/pose
)

target_link_libraries(test_pose_primitives PRIVATE
    GTest::gtest
    GTest::gtest_main
    stargazer_mvpose
    stargazer_preprocess
    nlohmann_json::nlohmann_json
    opencv_imgcodecs
    opencv_imgproc
    opencv_calib3d
    pthread
)

target_compile_definitions(test_pose_primitives PRIVATE
    STARGAZER_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

target_compile_features(test_pose_primitives PRIVATE cxx_std_20)
set_target_properties(test_pose_primitives PROPERTIES CXX_STANDARD 20)
add_test(NAME test_pose_primitives COMMAND test_pose_primitives)
