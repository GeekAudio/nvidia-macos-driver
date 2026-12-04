# Match b12921's backend source selection, including its generated template list.
set(cuda_src "${GGML_SOURCE_DIR}/src/ggml-cuda")
file(SHA256 "${cuda_src}/CMakeLists.txt" source_rules_sha)
file(SHA256 "${GGML_SOURCE_DIR}/cmake/common.cmake" common_rules_sha)
if(NOT source_rules_sha STREQUAL "2ded7ecb6f9aecc42621724c8a134a6ce0a1804a0bec2b9d738a319b64f734bb" OR
   NOT common_rules_sha STREQUAL "f4d28f9aa50c19c1f2d3839cffe8a75eba6fdd9e1622da9d939dcde909888361")
    message(FATAL_ERROR "The CUDA source-selection rules differ from llama.cpp b12921")
endif()

set(NVK_CUDA_SDK_BIN "$ENV{NVK_CUDA_SDK_BIN}" CACHE PATH "Native macOS CUDA SDK binaries")
set(COMPILE_CU_OBJECT "$ENV{COMPILE_CU_OBJECT}" CACHE FILEPATH "CUDA to Mach-O compiler wrapper")
if(NOT COMPILE_CU_OBJECT)
    set(COMPILE_CU_OBJECT "${NVK_CUDA_SDK_BIN}/compile-cu-object")
endif()
get_filename_component(compiler_dir "${COMPILE_CU_OBJECT}" DIRECTORY)
set(entry_checker "$ENV{ENTRY_CHECKER}")
if(NOT entry_checker)
    set(entry_checker "${compiler_dir}/verify_host_entries.py")
endif()
set(CUBLAS_INCLUDE "$ENV{CUBLAS_INCLUDE}" CACHE PATH "Official cuBLAS headers")
set(NVML_INCLUDE "$ENV{NVML_INCLUDE}" CACHE PATH "Official NVML headers")
set(NVK_CUDA_GPU_ARCH "sm_86" CACHE STRING "Native CUDA device target")
set_property(CACHE NVK_CUDA_GPU_ARCH PROPERTY STRINGS sm_86 sm_89)
if(NOT NVK_CUDA_GPU_ARCH MATCHES "^sm_(86|89)$")
    message(FATAL_ERROR "NVK_CUDA_GPU_ARCH must be sm_86 or sm_89")
endif()
set(cuda_object_root "${CMAKE_CURRENT_BINARY_DIR}/cuda-objects")
if(NOT NVK_CUDA_GPU_ARCH STREQUAL "sm_86")
    string(APPEND cuda_object_root "/${NVK_CUDA_GPU_ARCH}")
endif()
set(quantize_split_recipe "${CMAKE_CURRENT_LIST_DIR}/build-quantize-split.sh")
set(quantize_split_assembler "${CMAKE_CURRENT_LIST_DIR}/assemble-quantize-split.py")
set(quantize_ptxjit "$ENV{PTXJIT}")
if(NOT quantize_ptxjit)
    set(quantize_ptxjit "${compiler_dir}/ptxjit")
endif()
set(quantize_make_nvfatbin "$ENV{MAKE_NVFATBIN}")
if(NOT quantize_make_nvfatbin)
    set(quantize_make_nvfatbin "${compiler_dir}/make_nvfatbin")
endif()
foreach(input IN ITEMS "${quantize_ptxjit}" "${quantize_make_nvfatbin}")
    if(NOT EXISTS "${input}")
        message(FATAL_ERROR "Missing quantize split tool ${input}")
    endif()
endforeach()
foreach(input IN ITEMS "${COMPILE_CU_OBJECT}" "${entry_checker}" "${CUBLAS_INCLUDE}/cublas_v2.h" "${NVML_INCLUDE}/nvml.h")
    if(NOT EXISTS "${input}")
        message(FATAL_ERROR "Missing CUDA backend build input ${input}")
    endif()
endforeach()

set(GGML_CUDA_FA_QUANTS "q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16;f8_e4m3-f8_e4m3")
include("${GGML_SOURCE_DIR}/cmake/common.cmake")
ggml_cuda_fattn_instances("${cuda_src}" attention_sources)
file(GLOB units CONFIGURE_DEPENDS "${cuda_src}/*.cu"
    "${cuda_src}/template-instances/mmq*.cu" "${cuda_src}/template-instances/mmf*.cu")
list(APPEND units ${attention_sources})
list(REMOVE_DUPLICATES units)
list(SORT units)
list(LENGTH units unit_count)
if(NOT unit_count EQUAL 152)
    message(FATAL_ERROR "Expected the 152 b12921 CUDA translation units, found ${unit_count}")
endif()

get_directory_property(defs COMPILE_DEFINITIONS)
list(TRANSFORM defs PREPEND "-D")
set(compile_flags -O2 -DNDEBUG -DGGML_BACKEND_DL -DGGML_CUDA_NO_VMM -DGGML_CUDA_NO_FA
    -DGGML_CUDA_NO_PEER_COPY ${defs} -I "${GGML_SOURCE_DIR}/include" -I "${GGML_SOURCE_DIR}/src"
    -I "${cuda_src}" -I "${NVML_INCLUDE}" -I "${CUBLAS_INCLUDE}")
option(GGML_CUDA_GRAPHS "Enable the upstream CUDA Graph execution path" OFF)
if(GGML_CUDA_GRAPHS)
    list(APPEND compile_flags -DGGML_CUDA_USE_GRAPHS)
endif()
file(GLOB public_headers CONFIGURE_DEPENDS "${GGML_SOURCE_DIR}/include/*.h" "${GGML_SOURCE_DIR}/src/*.h")
file(GLOB_RECURSE cuda_headers CONFIGURE_DEPENDS "${cuda_src}/*.cuh" "${cuda_src}/*.h" "${cuda_src}/*.hpp")
set(objects)
foreach(unit IN LISTS units)
    file(RELATIVE_PATH relative_unit "${cuda_src}" "${unit}")
    if("${relative_unit}" STREQUAL "ggml-cuda.cu")
        set(max_alloc_adapter_recipe "${CMAKE_CURRENT_LIST_DIR}/build-cuda-max-allocation-adapter.sh")
        set(max_alloc_adapter_patcher "${CMAKE_CURRENT_LIST_DIR}/prepare-cuda-max-allocation-adapter.py")
        foreach(input IN ITEMS "${max_alloc_adapter_recipe}" "${max_alloc_adapter_patcher}"
                "${CMAKE_CURRENT_LIST_DIR}/source.sha256")
            if(NOT EXISTS "${input}")
                message(FATAL_ERROR "Missing CUDA max-allocation adapter input ${input}")
            endif()
        endforeach()
        set(adapter_root "${cuda_object_root}/ggml-cuda-max-allocation")
        set(object "${adapter_root}/current/ggml-cuda.cu.o")
        add_custom_command(OUTPUT "${object}"
            COMMAND "${CMAKE_COMMAND}" -E env
                "GGML_SOURCE_DIR=${GGML_SOURCE_DIR}"
                "NVK_CUDA_GPU_ARCH=${NVK_CUDA_GPU_ARCH}"
                "NVK_CUDA_SDK_BIN=${NVK_CUDA_SDK_BIN}"
                "NVML_INCLUDE=${NVML_INCLUDE}"
                "CUBLAS_INCLUDE=${CUBLAS_INCLUDE}"
                "COMPILE_CU_OBJECT=${COMPILE_CU_OBJECT}"
                "ENTRY_CHECKER=${entry_checker}"
                "PTXJIT=${quantize_ptxjit}"
                "MAKE_NVFATBIN=${quantize_make_nvfatbin}"
                "MAX_ALLOC_ADAPTER_OUT=${adapter_root}"
                "${max_alloc_adapter_recipe}" -- ${compile_flags}
            DEPENDS "${unit}" "${max_alloc_adapter_recipe}" "${max_alloc_adapter_patcher}"
                "${CMAKE_CURRENT_LIST_DIR}/source.sha256"
                "${COMPILE_CU_OBJECT}" "${entry_checker}" "${quantize_ptxjit}"
                "${quantize_make_nvfatbin}" ${cuda_headers} ${public_headers}
            VERBATIM)
        list(APPEND objects "${object}")
    elseif("${relative_unit}" STREQUAL "quantize.cu")
        foreach(input IN ITEMS "${quantize_split_recipe}" "${quantize_split_assembler}"
                "${CMAKE_CURRENT_LIST_DIR}/quantize-registration-abi.txt"
                "${CMAKE_CURRENT_LIST_DIR}/quantize-split-glue.c.in"
                "${CMAKE_CURRENT_LIST_DIR}/source.sha256")
            if(NOT EXISTS "${input}")
                message(FATAL_ERROR "Missing quantize split recipe input ${input}")
            endif()
        endforeach()
        set(split_root "${cuda_object_root}/quantize-split")
        set(object "${split_root}/current/quantize.cu.o")
        set(glue_object "${split_root}/current/quantize-split-glue.o")
        add_custom_command(OUTPUT "${object}" "${glue_object}"
            COMMAND "${CMAKE_COMMAND}" -E env
                "GGML_SOURCE_DIR=${GGML_SOURCE_DIR}"
                "NVK_CUDA_GPU_ARCH=${NVK_CUDA_GPU_ARCH}"
                "NVK_CUDA_SDK_BIN=${NVK_CUDA_SDK_BIN}"
                "NVML_INCLUDE=${NVML_INCLUDE}"
                "CUBLAS_INCLUDE=${CUBLAS_INCLUDE}"
                "COMPILE_CU_OBJECT=${COMPILE_CU_OBJECT}"
                "ENTRY_CHECKER=${entry_checker}"
                "PTXJIT=${quantize_ptxjit}"
                "MAKE_NVFATBIN=${quantize_make_nvfatbin}"
                "QUANTIZE_SPLIT_OUT=${split_root}"
                "${quantize_split_recipe}" -- ${compile_flags}
            DEPENDS "${unit}" "${quantize_split_recipe}" "${quantize_split_assembler}"
                "${CMAKE_CURRENT_LIST_DIR}/quantize-registration-abi.txt"
                "${CMAKE_CURRENT_LIST_DIR}/quantize-split-glue.c.in"
                "${CMAKE_CURRENT_LIST_DIR}/source.sha256"
                "${COMPILE_CU_OBJECT}" "${entry_checker}" "${quantize_ptxjit}"
                "${quantize_make_nvfatbin}" ${cuda_headers} ${public_headers}
            VERBATIM)
        list(APPEND objects "${object}" "${glue_object}")
    else()
        set(object "${cuda_object_root}/${relative_unit}.o")
        get_filename_component(object_dir "${object}" DIRECTORY)
        add_custom_command(OUTPUT "${object}"
            COMMAND "${CMAKE_COMMAND}" -E make_directory "${object_dir}"
            COMMAND "${COMPILE_CU_OBJECT}" "--cuda-gpu-arch=${NVK_CUDA_GPU_ARCH}"
                ${compile_flags} -c "${unit}" -o "${object}"
            DEPENDS "${unit}" "${COMPILE_CU_OBJECT}" "${entry_checker}" ${cuda_headers} ${public_headers}
            VERBATIM)
        list(APPEND objects "${object}")
    endif()
endforeach()

set_source_files_properties(${objects} PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
add_library(ggml-cuda MODULE ${objects})
set_target_properties(ggml-cuda PROPERTIES LINKER_LANGUAGE CXX SUFFIX ".dylib"
    PREFIX "lib" OSX_ARCHITECTURES x86_64 BUILD_RPATH "${GGML_BASE_LIBRARY_DIR};${NVK_CUDA_SDK_BIN}")
target_link_options(ggml-cuda PRIVATE "LINKER:-undefined,error")
target_link_libraries(ggml-cuda PRIVATE ggml_base)
foreach(component IN ITEMS cuda cudart cublas cublasLt)
    set(library "${NVK_CUDA_SDK_BIN}/lib${component}.dylib")
    if(NOT EXISTS "${library}")
        message(FATAL_ERROR "Missing native SDK library ${library}")
    endif()
    target_link_libraries(ggml-cuda PRIVATE "${library}")
endforeach()
message(STATUS "Configured strict-link CUDA backend with ${unit_count} upstream translation units")
