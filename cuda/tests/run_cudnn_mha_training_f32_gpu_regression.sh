#!/bin/sh
set -eu

if [ "$#" -lt 5 ] || [ "$#" -gt 6 ]; then
    echo "usage: $0 <official-cudnn-include-dir> <cudnn-library> <cudart-library> <attn-cubin> <training-cubin> [cuda-include-dir]" >&2
    exit 2
fi

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
CUDA_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd -P)
CUDNN_INCLUDE_DIR=$1
CUDNN_LIBRARY=$2
CUDART_LIBRARY=$3
ATTN_CUBIN=$4
TRAINING_CUBIN=$5
CUDA_INCLUDE_DIR=${6:-"$CUDA_DIR/include"}
CC=${CC:-clang}
TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cudnn-mha-rtx.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM
CUDNN_DIR=$(CDPATH= cd -- "$(dirname -- "$CUDNN_LIBRARY")" && pwd -P)
CUDART_DIR=$(CDPATH= cd -- "$(dirname -- "$CUDART_LIBRARY")" && pwd -P)
CUDA_DRIVER_LIBRARY=${CUDA_DRIVER_LIBRARY:-"$CUDNN_DIR/libcuda_nvk.dylib"}
CUDA_DRIVER_DIR=$(CDPATH= cd -- "$(dirname -- "$CUDA_DRIVER_LIBRARY")" && pwd -P)
set -- -Wl,-rpath,"$CUDNN_DIR"
if [ "$CUDART_DIR" != "$CUDNN_DIR" ]; then
    set -- "$@" -Wl,-rpath,"$CUDART_DIR"
fi
if [ "$CUDA_DRIVER_DIR" != "$CUDNN_DIR" ] &&
   [ "$CUDA_DRIVER_DIR" != "$CUDART_DIR" ]; then
    set -- "$@" -Wl,-rpath,"$CUDA_DRIVER_DIR"
fi

test -f "$CUDNN_INCLUDE_DIR/cudnn_adv_v9.h"
test -f "$CUDNN_INCLUDE_DIR/cudnn_version.h"
test -f "$CUDNN_LIBRARY"
test -f "$CUDART_LIBRARY"
test -f "$CUDA_DRIVER_LIBRARY"

build_fixture() {
    name=$1
    shift
    "$CC" -std=c11 -O2 -Wall -Wextra -Werror -DNVK_TEST_OFFICIAL_HEADERS \
        -I "$CUDA_INCLUDE_DIR" -I "$CUDNN_INCLUDE_DIR" -I "$SCRIPT_DIR" -I "$CUDA_DIR" \
        "$@" \
        "$SCRIPT_DIR/cudnn_mha_training_f32_gpu_regression.c" \
        "$SCRIPT_DIR/cudnn_mha_training_f32_oracle.c" \
        "$CUDNN_LIBRARY" "$CUDART_LIBRARY" -lm \
        "$CUDA_DRIVER_LIBRARY" -pthread \
        -Wl,-rpath,"$CUDNN_DIR" \
        -o "$TEMP_DIR/cudnn_mha_training_f32_gpu_regression-$name"
}

build_fixture identity
build_fixture qkv-projected \
    -DNVK_MHA_TEST_KEY_DIM=2 -DNVK_MHA_TEST_Q_PROJ=4 \
    -DNVK_MHA_TEST_K_PROJ=4 -DNVK_MHA_TEST_V_PROJ=3

if [ "${NVK_MHA_GPU_FIXTURE_BUILD_ONLY:-0}" = 1 ]; then
    file "$TEMP_DIR/cudnn_mha_training_f32_gpu_regression-identity"
    file "$TEMP_DIR/cudnn_mha_training_f32_gpu_regression-qkv-projected"
    echo "PASS official cuDNN 9.28.1 identity/projected MHA fixture host links (GPU execution skipped)"
    exit 0
fi

test -f "$ATTN_CUBIN"
test -f "$TRAINING_CUBIN"

DYLD_LIBRARY_PATH="$CUDNN_DIR:$CUDART_DIR${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}" \
    NVK_CUDNN_ATTN_F32_CUBIN="$ATTN_CUBIN" \
    NVK_CUDNN_MHA_TRAINING_F32_CUBIN="$TRAINING_CUBIN" \
    "$TEMP_DIR/cudnn_mha_training_f32_gpu_regression-identity"

DYLD_LIBRARY_PATH="$CUDNN_DIR:$CUDART_DIR${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}" \
    NVK_CUDNN_ATTN_F32_CUBIN="$ATTN_CUBIN" \
    NVK_CUDNN_MHA_TRAINING_F32_CUBIN="$TRAINING_CUBIN" \
    "$TEMP_DIR/cudnn_mha_training_f32_gpu_regression-qkv-projected"
