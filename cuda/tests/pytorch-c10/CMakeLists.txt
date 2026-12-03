cmake_minimum_required(VERSION 3.27)
project(nvk_pytorch_c10_validation LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(BUILD_SHARED_LIBS ON)
set(BUILD_TEST OFF)
set(COMPILER_SUPPORTS_HIDDEN_VISIBILITY ON)

include("${PYTORCH_SOURCE}/cmake/public/utils.cmake")
add_library(fmt::fmt-header-only INTERFACE IMPORTED GLOBAL)
target_include_directories(fmt::fmt-header-only INTERFACE "${FMT_SOURCE}/include")
target_compile_definitions(fmt::fmt-header-only INTERFACE FMT_HEADER_ONLY)
add_library(nlohmann INTERFACE IMPORTED GLOBAL)
target_include_directories(nlohmann INTERFACE "${JSON_SOURCE}/include")
add_library(moodycamel INTERFACE IMPORTED GLOBAL)
target_include_directories(moodycamel INTERFACE "${PYTORCH_SOURCE}/third_party/concurrentqueue")
set(CPUINFO_BUILD_TOOLS OFF CACHE BOOL "")
set(CPUINFO_BUILD_UNIT_TESTS OFF CACHE BOOL "")
set(CPUINFO_BUILD_MOCK_TESTS OFF CACHE BOOL "")
set(CPUINFO_BUILD_BENCHMARKS OFF CACHE BOOL "")
add_subdirectory("${CPUINFO_SOURCE}" cpuinfo)

# Use PyTorch's normal CUDA target with the SDK Runtime dylib.
add_library(torch::cudart SHARED IMPORTED GLOBAL)
set_target_properties(torch::cudart PROPERTIES
    IMPORTED_LOCATION "${CUDA_SDK_BIN}/libcudart_nvk.dylib"
    INTERFACE_INCLUDE_DIRECTORIES "${CUDA_TOOLKIT_HEADERS}")
set(USE_CUDA ON)
add_subdirectory("${PYTORCH_SOURCE}/c10" c10)
target_compile_definitions(c10_cuda PUBLIC PYTORCH_C10_NVK_VMM)
target_link_libraries(c10_cuda PRIVATE "${CUDA_SDK_BIN}/libcuda_nvk.dylib")
target_link_options(c10_cuda PRIVATE "LINKER:-undefined,error")

add_executable(c10_cuda_smoke c10_cuda_smoke.cpp)
target_link_libraries(c10_cuda_smoke PRIVATE c10_cuda "${CUDA_SDK_BIN}/libcuda_nvk.dylib")
target_link_options(c10_cuda_smoke PRIVATE "LINKER:-undefined,error")
