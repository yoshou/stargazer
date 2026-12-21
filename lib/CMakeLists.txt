cmake_minimum_required(VERSION 3.18)

option(ENABLE_CUDA "Enable CUDA support" OFF)

if (ENABLE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit)
else()
    set(CMAKE_PREFIX_PATH /opt/rocm)

    enable_language(HIP)
    find_package(hip REQUIRED)
    find_package(hipblas REQUIRED)
    find_package(miopen REQUIRED)
    find_package(migraphx REQUIRED)
endif()

add_library(stargazer_voxelpose SHARED
    $<$<BOOL:${ENABLE_CUDA}>:${CMAKE_CURRENT_LIST_DIR}/pose/voxelpose.cu>
    $<$<NOT:$<BOOL:${ENABLE_CUDA}>>:${CMAKE_CURRENT_LIST_DIR}/pose/voxelpose.hip>
    ${CMAKE_CURRENT_LIST_DIR}/pose/voxelpose.cpp
)

target_compile_features(stargazer_voxelpose PRIVATE cxx_std_17 cuda_std_11)

target_include_directories(stargazer_voxelpose
    PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/pose
    ${CMAKE_CURRENT_LIST_DIR}/core
    $<$<BOOL:${ENABLE_ONNXRUNTIME_EXT}>:${ONNXRUNTIME_INCLUDE_DIRS}>
)

target_compile_definitions(stargazer_voxelpose
    PUBLIC
    $<$<BOOL:${ENABLE_CUDA}>:USE_TENSORRT>
    $<$<NOT:$<BOOL:${ENABLE_CUDA}>>:USE_MIGRAPHX>
)

if (ENABLE_CUDA)
    set_target_properties(stargazer_voxelpose PROPERTIES
        CXX_STANDARD 20
        LINKER_LANGUAGE CUDA C CXX
        CUDA_ARCHITECTURES OFF
        CUDA_RESOLVE_DEVICE_SYMBOLS ON
        CUDA_SEPARABLE_COMPILATION ON)

    target_link_libraries(stargazer_voxelpose
        glm::glm
        opencv_imgproc
        opencv_highgui
        opencv_features2d
        opencv_calib3d
        opencv_dnn
        $<$<BOOL:${ENABLE_ONNXRUNTIME_EXT}>:${ONNXRUNTIME_LIBS}>
        $<$<BOOL:${MSVC}>:${CUDAToolkit_LIBRARY_DIR}/cudnn.lib>
        $<$<NOT:$<BOOL:${MSVC}>>:cudnn>
        CUDA::cublas
        CUDA::cudart
        CUDA::cuda_driver
        spdlog::spdlog_header_only
        cereal::cereal
)
else()
    set_target_properties(stargazer_voxelpose PROPERTIES
        CXX_STANDARD 20
        LINKER_LANGUAGE HIP C CXX)

    target_link_libraries(stargazer_voxelpose
        glm::glm
        opencv_imgproc
        opencv_highgui
        opencv_features2d
        opencv_calib3d
        opencv_dnn
        hip::host
        roc::hipblas
        MIOpen
        migraphx::c
        /opt/rocm/lib/migraphx/lib/libmigraphx_tf.so
        spdlog::spdlog_header_only
        cereal::cereal
    )
endif()

add_library(stargazer_preprocess SHARED
    $<$<BOOL:${ENABLE_CUDA}>:${CMAKE_CURRENT_LIST_DIR}/pose/preprocess.cu>
    $<$<NOT:$<BOOL:${ENABLE_CUDA}>>:${CMAKE_CURRENT_LIST_DIR}/pose/preprocess.hip>
)

target_include_directories(stargazer_preprocess
    PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/pose
    ${CMAKE_CURRENT_LIST_DIR}/core
    $<$<BOOL:${ENABLE_ONNXRUNTIME_EXT}>:${ONNXRUNTIME_INCLUDE_DIRS}>
)

target_compile_definitions(stargazer_preprocess
    PUBLIC
    $<$<BOOL:${ENABLE_CUDA}>:USE_CUDA>
)

if (ENABLE_CUDA)
    set_target_properties(stargazer_preprocess PROPERTIES
        CXX_STANDARD 20
        LINKER_LANGUAGE CUDA C CXX
        CUDA_ARCHITECTURES OFF
        CUDA_RESOLVE_DEVICE_SYMBOLS ON
        CUDA_SEPARABLE_COMPILATION ON)

    target_link_libraries(stargazer_preprocess
        opencv_imgproc
        opencv_highgui
        opencv_features2d
        opencv_calib3d
        glm::glm
        unofficial::sqlite3::sqlite3
        $<$<BOOL:${ENABLE_ONNXRUNTIME_EXT}>:${ONNXRUNTIME_LIBS}>
        CUDA::cudart
        CUDA::cuda_driver
        Eigen3::Eigen
        spdlog::spdlog_header_only
        cereal::cereal
    )
else()
    set_target_properties(stargazer_preprocess PROPERTIES
        CXX_STANDARD 20
        LINKER_LANGUAGE HIP C CXX)

    target_link_libraries(stargazer_preprocess
        opencv_imgproc
        opencv_highgui
        opencv_features2d
        opencv_calib3d
        hip::host
        roc::hipblas
        MIOpen
        glm::glm
        unofficial::sqlite3::sqlite3
        $<$<BOOL:${ENABLE_ONNXRUNTIME_EXT}>:${ONNXRUNTIME_LIBS}>
        Eigen3::Eigen
        spdlog::spdlog_header_only
        cereal::cereal
    )
endif()

add_library(stargazer_mvpose
    ${CMAKE_CURRENT_LIST_DIR}/pose/mvpose.cpp
    ${CMAKE_CURRENT_LIST_DIR}/pose/robust_triangulation.cpp
    ${CMAKE_CURRENT_LIST_DIR}/pose/multiview_association.cpp
    ${CMAKE_CURRENT_LIST_DIR}/pose/body_bias_mlp.cpp
    ${CMAKE_CURRENT_LIST_DIR}/pose/hand_denoise_mlp.cpp
    $<$<BOOL:${ENABLE_CUDA}>:${CMAKE_CURRENT_LIST_DIR}/pose/rtm_inference_trt.cpp>
    $<$<NOT:$<BOOL:${ENABLE_CUDA}>>:${CMAKE_CURRENT_LIST_DIR}/pose/rtm_inference_mgx.cpp>
)

target_include_directories(stargazer_mvpose
    PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/pose
    ${CMAKE_CURRENT_LIST_DIR}/core
    $<$<BOOL:${ENABLE_ONNXRUNTIME_EXT}>:${ONNXRUNTIME_INCLUDE_DIRS}>
)

target_compile_definitions(stargazer_mvpose
    PUBLIC
    $<$<BOOL:${ENABLE_CUDA}>:USE_CUDA>
    $<$<NOT:$<BOOL:${ENABLE_CUDA}>>:USE_MIGRAPHX>
)

if (ENABLE_CUDA)
    target_link_libraries(stargazer_mvpose
        stargazer_preprocess
        glm::glm
        Eigen3::Eigen
        opencv_imgproc
        opencv_calib3d
        opencv_dnn
        $<$<BOOL:${ENABLE_ONNXRUNTIME_EXT}>:${ONNXRUNTIME_LIBS}>
        CUDA::cudart
        CUDA::cuda_driver
        nvinfer
        spdlog::spdlog_header_only
    )
else()
    target_link_libraries(stargazer_mvpose
        stargazer_preprocess
        glm::glm
        Eigen3::Eigen
        opencv_imgproc
        opencv_calib3d
        opencv_dnn
        hip::host
        migraphx::c
        /opt/rocm/lib/migraphx/lib/libmigraphx_tf.so
        spdlog::spdlog_header_only
    )
endif()


set_target_properties(stargazer_mvpose PROPERTIES
    CXX_STANDARD 20)

add_library(stargazer_mvp
    ${CMAKE_CURRENT_LIST_DIR}/pose/mvp.cpp
)

target_include_directories(stargazer_mvp
    PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/pose
    ${CMAKE_CURRENT_LIST_DIR}/core
    $<$<BOOL:${ENABLE_ONNXRUNTIME_EXT}>:${ONNXRUNTIME_INCLUDE_DIRS}>
)

target_compile_definitions(stargazer_mvp
    PUBLIC
    $<$<BOOL:${ENABLE_CUDA}>:USE_CUDA>
)

if (ENABLE_CUDA)
    target_link_libraries(stargazer_mvp
        glm::glm
        opencv_imgproc
        opencv_calib3d
        stargazer_preprocess
        CUDA::cudart
        CUDA::cuda_driver
        nvinfer
        spdlog::spdlog_header_only
    )
else()
    target_link_libraries(stargazer_mvp
        glm::glm
        opencv_imgproc
        opencv_calib3d
        spdlog::spdlog_header_only
    )
endif()

set_target_properties(stargazer_mvp PROPERTIES
    CXX_STANDARD 20)

add_library(stargazer_dust3r
    ${CMAKE_CURRENT_LIST_DIR}/dust3r/dust3r.cpp
    ${CMAKE_CURRENT_LIST_DIR}/dust3r/dust3r_alignment.cpp
    ${CMAKE_CURRENT_LIST_DIR}/dust3r/dust3r_optimizer.cpp
    ${CMAKE_CURRENT_LIST_DIR}/dust3r/dust3r_calibration.cpp
)

target_include_directories(stargazer_dust3r
    PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/dust3r
    ${CMAKE_CURRENT_LIST_DIR}/core
    $<$<BOOL:${ENABLE_ONNXRUNTIME_EXT}>:${ONNXRUNTIME_INCLUDE_DIRS}>
)

target_compile_definitions(stargazer_dust3r
    PUBLIC
    $<$<BOOL:${ENABLE_CUDA}>:USE_CUDA>
)

if (ENABLE_CUDA)
    target_link_libraries(stargazer_dust3r
        glm::glm
        Eigen3::Eigen
        Ceres::ceres
        gflags::gflags
        opencv_imgproc
        opencv_calib3d
        opencv_flann
        $<$<BOOL:${ENABLE_ONNXRUNTIME_EXT}>:${ONNXRUNTIME_LIBS}>
        CUDA::cudart
        CUDA::cuda_driver
        spdlog::spdlog_header_only
        cereal::cereal
    )
else()
    target_link_libraries(stargazer_dust3r
        glm::glm
        Eigen3::Eigen
        Ceres::ceres
        gflags::gflags
        opencv_imgproc
        opencv_calib3d
        opencv_flann
        hip::host
        $<$<BOOL:${ENABLE_ONNXRUNTIME_EXT}>:${ONNXRUNTIME_LIBS}>
        spdlog::spdlog_header_only
        cereal::cereal
    )
endif()

set_target_properties(stargazer_dust3r PROPERTIES
    CXX_STANDARD 20)

add_library(stargazer_mast3r
    ${CMAKE_CURRENT_LIST_DIR}/mast3r/mast3r.cpp
)

target_include_directories(stargazer_mast3r
    PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/mast3r
    ${CMAKE_CURRENT_LIST_DIR}/dust3r
    ${CMAKE_CURRENT_LIST_DIR}/core
    $<$<BOOL:${ENABLE_ONNXRUNTIME_EXT}>:${ONNXRUNTIME_INCLUDE_DIRS}>
)

target_compile_definitions(stargazer_mast3r
    PUBLIC
    $<$<BOOL:${ENABLE_CUDA}>:USE_CUDA>
)

target_link_libraries(stargazer_mast3r
    glm::glm
    opencv_imgproc
    stargazer_dust3r
    $<$<BOOL:${ENABLE_ONNXRUNTIME_EXT}>:${ONNXRUNTIME_LIBS}>
    spdlog::spdlog_header_only
)

set_target_properties(stargazer_mast3r PROPERTIES
    CXX_STANDARD 20)

add_library(stargazer
    ${CMAKE_CURRENT_LIST_DIR}/core/parameters.cpp
    ${CMAKE_CURRENT_LIST_DIR}/core/config.cpp
    ${CMAKE_CURRENT_LIST_DIR}/core/graph_builder.cpp
    ${CMAKE_CURRENT_LIST_DIR}/core/pipeline.cpp
    ${CMAKE_CURRENT_LIST_DIR}/reconstruction/triangulation.cpp
    ${CMAKE_CURRENT_LIST_DIR}/reconstruction/correspondance.cpp
    ${CMAKE_CURRENT_LIST_DIR}/reconstruction/reconstruction.cpp
    ${CMAKE_CURRENT_LIST_DIR}/calibration/bundle_adjust_data.cpp
    ${CMAKE_CURRENT_LIST_DIR}/calibration/calibration.cpp
    ${CMAKE_CURRENT_LIST_DIR}/calibration/board_calibration.cpp
)

target_compile_definitions(stargazer
    PUBLIC
    $<$<BOOL:${MSVC}>:GLOG_NO_ABBREVIATED_SEVERITIES>
    GLOG_USE_GLOG_EXPORT
)

target_include_directories(stargazer
    PUBLIC
    ${CMAKE_CURRENT_LIST_DIR}
    ${CMAKE_CURRENT_LIST_DIR}/core
    ${CMAKE_CURRENT_LIST_DIR}/calibration
    ${CMAKE_CURRENT_LIST_DIR}/reconstruction
    ${CMAKE_CURRENT_LIST_DIR}/dust3r
    ${CMAKE_CURRENT_LIST_DIR}/mast3r
    ${CMAKE_CURRENT_LIST_DIR}/pose
    ${CMAKE_CURRENT_LIST_DIR}/nodes/core
    ${CMAKE_CURRENT_LIST_DIR}/nodes/io
    ${CMAKE_CURRENT_LIST_DIR}/nodes/calibration
    ${CMAKE_CURRENT_LIST_DIR}/nodes/reconstruct
)

target_link_libraries(stargazer
    glm::glm
    Eigen3::Eigen
    opencv_imgproc
    unofficial::sqlite3::sqlite3
    stargazer_dust3r
    stargazer_mast3r
    $<$<NOT:$<BOOL:${MSVC}>>:pthread>
    $<$<NOT:$<BOOL:${MSVC}>>:stdc++fs>
)

set_target_properties(stargazer PROPERTIES
    CXX_STANDARD 20)
