cmake_minimum_required(VERSION 3.22)
project(ggml_cuda_graph_client LANGUAGES CXX)

set(GGML_SOURCE_DIR "" CACHE PATH "Pinned upstream ggml source tree")
set(GGML_BASE_DYLIB "" CACHE FILEPATH "Matching libggml-base shared library")

if(NOT EXISTS "${GGML_SOURCE_DIR}/include/ggml.h")
    message(FATAL_ERROR "GGML_SOURCE_DIR must point to the upstream ggml source root")
endif()
if(NOT EXISTS "${GGML_BASE_DYLIB}")
    message(FATAL_ERROR "GGML_BASE_DYLIB must point to the matching libggml-base library")
endif()

get_filename_component(GGML_BASE_LIBRARY_DIR "${GGML_BASE_DYLIB}" DIRECTORY)

add_library(ggml_base SHARED IMPORTED GLOBAL)
set_target_properties(ggml_base PROPERTIES
    IMPORTED_LOCATION "${GGML_BASE_DYLIB}"
    INTERFACE_INCLUDE_DIRECTORIES "${GGML_SOURCE_DIR}/include")

add_executable(ggml_graph_client ggml_graph_client.cpp)
target_compile_features(ggml_graph_client PRIVATE cxx_std_17)
target_link_libraries(ggml_graph_client PRIVATE ggml_base ${CMAKE_DL_LIBS})
set_target_properties(ggml_graph_client PROPERTIES
    BUILD_RPATH "${GGML_BASE_LIBRARY_DIR}")

add_executable(ggml_q4k_preflight ggml_q4k_preflight.cpp)
target_compile_features(ggml_q4k_preflight PRIVATE cxx_std_17)
target_link_libraries(ggml_q4k_preflight PRIVATE ggml_base ${CMAKE_DL_LIBS})
set_target_properties(ggml_q4k_preflight PROPERTIES
    BUILD_RPATH "${GGML_BASE_LIBRARY_DIR}")

option(BUILD_GGML_CUDA_PLUGIN "Compile and strictly link the pinned upstream CUDA backend" OFF)
if(BUILD_GGML_CUDA_PLUGIN)
    include(build-backend.cmake)

    add_executable(ggml_cuda_max_allocation_preflight ggml_cuda_max_allocation_preflight.cpp)
    target_compile_features(ggml_cuda_max_allocation_preflight PRIVATE cxx_std_17)
    target_include_directories(ggml_cuda_max_allocation_preflight PRIVATE
        "${CMAKE_CURRENT_LIST_DIR}/../../include")
    target_link_libraries(ggml_cuda_max_allocation_preflight PRIVATE ggml_base ${CMAKE_DL_LIBS})
    set_target_properties(ggml_cuda_max_allocation_preflight PROPERTIES
        BUILD_RPATH "${GGML_BASE_LIBRARY_DIR};${NVK_CUDA_SDK_BIN}")
endif()
