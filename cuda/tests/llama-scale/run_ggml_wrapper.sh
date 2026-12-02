#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"

: "${LLAMA_SOURCE_DIR:?set to the pinned llama.cpp checkout}"
: "${CUDA_RUNTIME_INCLUDE:?set to the official CUDA Runtime headers}"
: "${CUDA_CRT_INCLUDE:?set to the official CUDA CRT headers}"
: "${CCCL_INCLUDE:?set to the official CUDA CCCL headers}"
: "${CUBLAS_INCLUDE:?set to the official CUDA cuBLAS headers}"
: "${CURAND_INCLUDE:?set to the official CUDA cuRAND headers}"
: "${CLANG:?set to the CUDA-capable LLVM Clang used by rebuild-scale.sh}"
: "${NVK_CUDA_SDK_BIN:?set to the SDK bin directory containing the NVK CUDA libraries}"
: "${CUDA_VK_ICD_LIBRARY:?set to the selected NVK renderer library}"
: "${GGML_BASE_DYLIB:?set to libggml-base built from the same pinned checkout with CUDA disabled}"
: "${BUILD_OUT:?set to an absolute private build-output directory}"
: "${SCALE_OBJ:?set to the absolute path of scale.host.fatbin.o}"

[[ "$BUILD_OUT" == /* ]] || {
    printf 'BUILD_OUT must be absolute: %s\n' "$BUILD_OUT" >&2
    exit 2
}
[[ "$SCALE_OBJ" == /* ]] || {
    printf 'SCALE_OBJ must be absolute: %s\n' "$SCALE_OBJ" >&2
    exit 2
}
mkdir -p "$BUILD_OUT"
BUILD_OUT="$(cd -- "$BUILD_OUT" && pwd -P)"

absolute_file() {
    local parent
    parent="$(cd -- "$(dirname -- "$1")" && pwd -P)"
    printf '%s/%s\n' "$parent" "$(basename -- "$1")"
}

LLAMA_SOURCE_DIR="$(cd -- "$LLAMA_SOURCE_DIR" && pwd -P)"
NVK_CUDA_SDK_BIN="$(cd -- "$NVK_CUDA_SDK_BIN" && pwd -P)"
CUDA_VK_ICD_LIBRARY="$(absolute_file "$CUDA_VK_ICD_LIBRARY")"
GGML_BASE_DYLIB="$(absolute_file "$GGML_BASE_DYLIB")"
SCALE_OBJ="$(absolute_file "$SCALE_OBJ")"
SCALE_OBJ_VARIANT="${SCALE_OBJ_VARIANT-sm_86 release-opt host object with embedded NVIDIA fatbin}"
CXX="${CXX-clang++}"

HOST_SOURCE="$LLAMA_SOURCE_DIR/ggml/src/ggml-cuda/scale.cu"
WRAPPER_SOURCE="$SCRIPT_DIR/scale_ggml_wrapper.cpp"
HOST_PRELUDE="$BUILD_OUT/scale-host-prelude.h"
SCALE_CUBIN="$(dirname -- "$SCALE_OBJ")/scale.sm_86.cubin"
WRAPPER_OBJECT="$BUILD_OUT/scale_ggml_wrapper.o"
TEST_BINARY="$BUILD_OUT/ggml_scale_wrapper"
INPUTS_LOG="$BUILD_OUT/ggml_scale_wrapper-inputs.log"
RUN_LOG="$BUILD_OUT/ggml_scale_wrapper-dyld.log"

cat > "$HOST_PRELUDE" <<'EOF'
extern "C" cudaError_t CUDARTAPI cudaConfigureCall(dim3 grid, dim3 block, size_t shared_memory_bytes, cudaStream_t stream);
EOF

sha256_file() {
    if command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | awk '{print $1}'
    else
        sha256sum "$1" | awk '{print $1}'
    fi
}

for path in "$HOST_SOURCE" "$LLAMA_SOURCE_DIR/ggml/src/ggml-cuda/common.cuh" \
    "$LLAMA_SOURCE_DIR/ggml/src/ggml-cuda/graph.cuh" \
    "$LLAMA_SOURCE_DIR/ggml/src/ggml-cuda/scale.cuh" \
    "$WRAPPER_SOURCE" "$HOST_PRELUDE" "$SCALE_OBJ" "$GGML_BASE_DYLIB" \
    "$SCALE_CUBIN" \
    "$CUDA_RUNTIME_INCLUDE/cuda_runtime.h" \
    "$CUDA_CRT_INCLUDE/crt/host_config.h" "$CCCL_INCLUDE/nv/target" \
    "$CUBLAS_INCLUDE/cublasLt.h" "$CURAND_INCLUDE/curand_mtgp32_kernel.h" \
    "$NVK_CUDA_SDK_BIN/libcudart_nvk.dylib" \
    "$NVK_CUDA_SDK_BIN/libcuda_nvk.dylib" "$CUDA_VK_ICD_LIBRARY"; do
    [[ -e "$path" ]] || { printf 'missing dependency: %s\n' "$path" >&2; exit 2; }
done

if [[ -d "$LLAMA_SOURCE_DIR/.git" ]]; then
    UPSTREAM_COMMIT="$(git -C "$LLAMA_SOURCE_DIR" rev-parse HEAD)"
    [[ "$UPSTREAM_COMMIT" == "08dc1cea9e96f2f6fab5ba0dcb29d5f2b802090d" ]] || {
        printf 'llama.cpp commit mismatch: expected 08dc1cea9e96f2f6fab5ba0dcb29d5f2b802090d, got %s\n' \
            "$UPSTREAM_COMMIT" >&2
        exit 3
    }
fi

ln -sf "$GGML_BASE_DYLIB" "$BUILD_OUT/libggml-base.1.dylib"
{
    printf 'UPSTREAM_COMMIT=08dc1cea9e96f2f6fab5ba0dcb29d5f2b802090d\n'
    printf 'SCALE_OBJ=%s\n' "$SCALE_OBJ"
    printf 'SCALE_OBJ_VARIANT=%s\n' "$SCALE_OBJ_VARIANT"
    printf 'SCALE_OBJ_SHA256=%s\n' "$(sha256_file "$SCALE_OBJ")"
    printf 'SCALE_CUBIN_SHA256=%s\n' "$(sha256_file "$SCALE_CUBIN")"
    printf 'GGML_BASE_DYLIB=%s\n' "$GGML_BASE_DYLIB"
    printf 'NVK_CUDA_SDK_BIN=%s\n' "$NVK_CUDA_SDK_BIN"
    printf 'LIBCUDART_NVK_SHA256=%s\n' "$(sha256_file "$NVK_CUDA_SDK_BIN/libcudart_nvk.dylib")"
    printf 'LIBCUDA_NVK_SHA256=%s\n' "$(sha256_file "$NVK_CUDA_SDK_BIN/libcuda_nvk.dylib")"
    printf 'CUDA_VK_ICD_LIBRARY=%s\n' "$CUDA_VK_ICD_LIBRARY"
    printf 'RENDERER_SHA256=%s\n' "$(sha256_file "$CUDA_VK_ICD_LIBRARY")"
} > "$INPUTS_LOG"
cat "$INPUTS_LOG"

if ! "$CLANG" -x cuda --cuda-host-only --cuda-gpu-arch=sm_86 \
    -nocudainc -nocudalib \
    -include __clang_cuda_runtime_wrapper.h \
    -include "$HOST_PRELUDE" \
    -D_ALLOW_UNSUPPORTED_LIBCPP \
    -std=c++17 -O2 \
    -I"$CUDA_RUNTIME_INCLUDE" -I"$CUDA_CRT_INCLUDE" -I"$CCCL_INCLUDE" \
    -I"$CUBLAS_INCLUDE" -I"$CURAND_INCLUDE" \
    -I"$LLAMA_SOURCE_DIR/ggml/include" \
    -I"$LLAMA_SOURCE_DIR/ggml/src" \
    -I"$LLAMA_SOURCE_DIR/ggml/src/ggml-cuda" \
    -c "$WRAPPER_SOURCE" -o "$WRAPPER_OBJECT" \
    > "$BUILD_OUT/ggml_scale_wrapper-build.log" 2>&1; then
    cat "$BUILD_OUT/ggml_scale_wrapper-build.log" >&2
    exit 4
fi

if ! "$CXX" -std=c++17 -O2 \
    -L"$NVK_CUDA_SDK_BIN" \
    -Wl,-rpath,"$NVK_CUDA_SDK_BIN" \
    -Wl,-rpath,"$BUILD_OUT" \
    "$WRAPPER_OBJECT" "$SCALE_OBJ" "$GGML_BASE_DYLIB" \
    -lcudart_nvk -lcuda_nvk \
    -o "$TEST_BINARY" \
    > "$BUILD_OUT/ggml_scale_wrapper-link.log" 2>&1; then
    cat "$BUILD_OUT/ggml_scale_wrapper-link.log" >&2
    exit 5
fi

if env -u GGML_CUDA_PDL -u DYLD_INSERT_LIBRARIES \
    CUDA_VK_ICD_LIBRARY="$CUDA_VK_ICD_LIBRARY" \
    DYLD_LIBRARY_PATH="$BUILD_OUT:$NVK_CUDA_SDK_BIN" \
    DYLD_PRINT_LIBRARIES=1 \
    "$TEST_BINARY" > "$RUN_LOG" 2>&1; then
    cat "$RUN_LOG"
else
    status=$?
    cat "$RUN_LOG" >&2
    exit "$status"
fi

for expected_library in "$NVK_CUDA_SDK_BIN/libcudart_nvk.dylib" \
    "$NVK_CUDA_SDK_BIN/libcuda_nvk.dylib" "$CUDA_VK_ICD_LIBRARY"; do
    grep -F "$expected_library" "$RUN_LOG" >/dev/null || {
        printf 'dyld trace did not load the requested library: %s\n' \
            "$expected_library" >&2
        exit 6
    }
done

grep -F 'PASS original b12921 ggml_cuda_op_scale host wrapper: 11 cases' \
    "$RUN_LOG" >/dev/null || {
    printf 'ggml scale host-wrapper acceptance summary missing from run log\n' >&2
    exit 7
}

printf 'PASS ggml CUDA scale wrapper; inputs: %s; dyld trace: %s\n' \
    "$INPUTS_LOG" "$RUN_LOG"
