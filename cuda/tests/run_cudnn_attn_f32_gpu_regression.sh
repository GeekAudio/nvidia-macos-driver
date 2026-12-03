#!/bin/sh
set -eu

if [ "$#" -lt 4 ] || [ "$#" -gt 5 ]; then
    echo "usage: $0 <official-cudnn-include-dir> <cudnn-library> <cudart-library> <attn-cubin> [cuda-include-dir]" >&2
    exit 2
fi

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
CUDA_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd -P)
CUDNN_INCLUDE_DIR=$1
CUDNN_LIBRARY=$2
CUDART_LIBRARY=$3
ATTN_CUBIN=$4
CUDA_INCLUDE_DIR=${5:-"$CUDA_DIR/include"}
CC=${CC:-clang}
TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cudnn-attn-rtx.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM
CUDNN_DIR=$(CDPATH= cd -- "$(dirname -- "$CUDNN_LIBRARY")" && pwd -P)
CUDART_DIR=$(CDPATH= cd -- "$(dirname -- "$CUDART_LIBRARY")" && pwd -P)

test -f "$CUDNN_INCLUDE_DIR/cudnn_adv_v9.h"
"$CC" -std=c11 -O2 -Wall -Wextra -Werror -DNVK_TEST_OFFICIAL_HEADERS \
    -I "$CUDNN_INCLUDE_DIR" -I "$CUDA_INCLUDE_DIR" -I "$SCRIPT_DIR" \
    "$SCRIPT_DIR/cudnn_attn_f32_gpu_regression.c" \
    "$SCRIPT_DIR/cudnn_attn_f32_oracle.c" \
    "$CUDNN_LIBRARY" "$CUDART_LIBRARY" -lm \
    -Wl,-rpath,"$CUDNN_DIR" -Wl,-rpath,"$CUDART_DIR" \
    -o "$TEMP_DIR/cudnn_attn_f32_gpu_regression"

DYLD_LIBRARY_PATH="$CUDNN_DIR:$CUDART_DIR${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}" \
    NVK_CUDNN_ATTN_F32_CUBIN="$ATTN_CUBIN" \
    "$TEMP_DIR/cudnn_attn_f32_gpu_regression"
