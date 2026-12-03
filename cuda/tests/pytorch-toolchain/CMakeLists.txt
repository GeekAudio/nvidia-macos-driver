cmake_minimum_required(VERSION 3.27)

project(pytorch_darwin_cuda_toolchain_probe LANGUAGES CXX)

option(TRY_NATIVE_CMAKE_CUDA
    "Ask CMake to enable CUDA with the real Clang compiler and supplied SDK root"
    OFF)

if(TORCH_NVKCuda_ROOT)
    set(CMAKE_CXX_STANDARD 17)
    set(CAFFE2_USE_CUDA ON)
    set(CAFFE2_USE_CUDNN ON)
    include("${PYTORCH_SOURCE}/cmake/public/cuda.cmake")
    if(NOT CAFFE2_USE_CUDA OR NOT CAFFE2_USE_CUDNN OR NOT TARGET torch::cudnn)
        message(FATAL_ERROR "PyTorch CUDA and cuDNN discovery did not succeed")
    endif()
    add_executable(pytorch_cuda_discovery_probe link_probe.cpp vector_add.cu)
    target_compile_definitions(pytorch_cuda_discovery_probe PRIVATE NVK_TEST_CUDNN)
    target_link_libraries(pytorch_cuda_discovery_probe PRIVATE torch::cudart torch::cudnn)
    target_link_options(pytorch_cuda_discovery_probe PRIVATE "-Wl,-undefined,error")
    return()
endif()

if(TRY_NATIVE_CMAKE_CUDA)
    # This branch deliberately enables CUDA through CMake's native compiler
    # frontend. The caller must pass the real LLVM Clang binary as
    # CMAKE_CUDA_COMPILER; there is no nvcc-identity wrapper in this harness.
    enable_language(CUDA)
    add_executable(native_cuda_frontend_probe link_probe.cpp vector_add.cu)
    set_target_properties(native_cuda_frontend_probe PROPERTIES
        CUDA_ARCHITECTURES 86
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
        CUDA_RUNTIME_LIBRARY NONE)
    target_include_directories(native_cuda_frontend_probe PRIVATE
        "${CUDA_RUNTIME_INCLUDE}"
        "${CUDA_CRT_INCLUDE}"
        "${CCCL_INCLUDE}"
        "${CURAND_INCLUDE}")
    target_link_libraries(native_cuda_frontend_probe PRIVATE
        "${CUDA_SDK}/bin/libcudart_nvk.dylib")
    target_link_options(native_cuda_frontend_probe PRIVATE
        "-Wl,-undefined,error")
    return()
endif()

foreach(required_var IN ITEMS
        CUDA_SDK
        CUDA_COMPILER
        CUDA_LLC
        CUDA_RUNTIME_INCLUDE
        CUDA_CRT_INCLUDE
        CCCL_INCLUDE
        CURAND_INCLUDE
        CUDA_LIBDEVICE
        NVJITLINK
        NVFATBIN
        MACOS_SYSROOT)
    if(NOT DEFINED ${required_var} OR "${${required_var}}" STREQUAL "")
        message(FATAL_ERROR "Set -D${required_var}=... (see README.md)")
    endif()
endforeach()

set(cuda_object "${CMAKE_CURRENT_BINARY_DIR}/vector_add.cu.o")
set(cuda_depfile "${CMAKE_CURRENT_BINARY_DIR}/vector_add.cu.d")
add_custom_command(
    OUTPUT "${cuda_object}"
    COMMAND "${CMAKE_COMMAND}" -E env
        "CLANG=${CUDA_COMPILER}"
        "LLC=${CUDA_LLC}"
        "MACOS_SYSROOT=${MACOS_SYSROOT}"
        "CUDA_RUNTIME_INCLUDE=${CUDA_RUNTIME_INCLUDE}"
        "CUDA_CRT_INCLUDE=${CUDA_CRT_INCLUDE}"
        "CCCL_INCLUDE=${CCCL_INCLUDE}"
        "CURAND_INCLUDE=${CURAND_INCLUDE}"
        "CUDA_LIBDEVICE=${CUDA_LIBDEVICE}"
        "NVJITLINK=${NVJITLINK}"
        "NVFATBIN=${NVFATBIN}"
        "${CUDA_SDK}/bin/compile-cu-object"
        -std=c++17 -O2 -DNDEBUG
        -MMD -MF "${cuda_depfile}" -MQ "${cuda_object}"
        -c "${CMAKE_CURRENT_SOURCE_DIR}/vector_add.cu"
        -o "${cuda_object}"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/vector_add.cu"
            "${CUDA_SDK}/bin/compile-cu-object"
    DEPFILE "${cuda_depfile}"
    COMMENT "Compiling sm_86 CUDA kernel and Darwin host stub with LLVM Clang"
    VERBATIM)

set_source_files_properties("${cuda_object}" PROPERTIES
    GENERATED TRUE
    EXTERNAL_OBJECT TRUE)

add_executable(cuda_host_link_probe link_probe.cpp "${cuda_object}")
target_compile_features(cuda_host_link_probe PRIVATE cxx_std_17)
target_include_directories(cuda_host_link_probe PRIVATE
    "${CUDA_RUNTIME_INCLUDE}"
    "${CUDA_CRT_INCLUDE}")
target_link_libraries(cuda_host_link_probe PRIVATE
    "${CUDA_SDK}/bin/libcudart_nvk.dylib")
target_link_options(cuda_host_link_probe PRIVATE
    "-Wl,-undefined,error")
