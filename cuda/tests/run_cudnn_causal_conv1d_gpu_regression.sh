#!/bin/sh
set -eu

if [ "$#" -lt 4 ] || [ "$#" -gt 5 ]; then
    echo "usage: $0 <official-cudnn-include-dir> <cudnn-library> <cudart-library> <causal-cubin> [cuda-include-dir]" >&2
    exit 2
fi

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
CUDA_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd -P)
CUDNN_INCLUDE_DIR=$1
CUDNN_LIBRARY=$2
CUDART_LIBRARY=$3
CAUSAL_CUBIN=$4
CUDA_INCLUDE_DIR=${5:-"$CUDA_DIR/include"}
CC=${CC:-clang}
TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cudnn-causal-rtx.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM
CUDNN_DIR=$(CDPATH= cd -- "$(dirname -- "$CUDNN_LIBRARY")" && pwd -P)
CUDART_DIR=$(CDPATH= cd -- "$(dirname -- "$CUDART_LIBRARY")" && pwd -P)

test -f "$CUDNN_INCLUDE_DIR/cudnn.h"
test -f "$CUDNN_INCLUDE_DIR/cudnn_subquadratic_ops.h"
"$CC" -std=c11 -O2 -Wall -Wextra \
    -I "$CUDNN_INCLUDE_DIR" -I "$CUDA_INCLUDE_DIR" \
    "$SCRIPT_DIR/cudnn_causal_conv1d_gpu_regression.c" \
    "$CUDNN_LIBRARY" "$CUDART_LIBRARY" -lm \
    -Wl,-rpath,"$CUDNN_DIR" -Wl,-rpath,"$CUDART_DIR" \
    -o "$TEMP_DIR/cudnn_causal_conv1d_gpu_regression"

DYLD_LIBRARY_PATH="$CUDNN_DIR:$CUDART_DIR${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}" \
    NVK_CUDNN_CAUSAL_CONV1D_CUBIN="$CAUSAL_CUBIN" \
    "$TEMP_DIR/cudnn_causal_conv1d_gpu_regression"
