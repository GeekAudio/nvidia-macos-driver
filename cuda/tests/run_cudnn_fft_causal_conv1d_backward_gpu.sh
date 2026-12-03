#!/bin/sh
set -eu

if [ "$#" -lt 5 ] || [ "$#" -gt 6 ]; then
    echo "usage: $0 <official-cudnn-include-dir> <cudnn-library> <cufft-library> <cudart-library> <fft-bwd-cubin> [cuda-include-dir]" >&2
    exit 2
fi

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
CUDA_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd -P)
CUDNN_INCLUDE_DIR=$1
CUDNN_LIBRARY=$2
CUFFT_LIBRARY=$3
CUDART_LIBRARY=$4
FFT_CUBIN=$5
CUDA_INCLUDE_DIR=${6:-"$CUDA_DIR/include"}
CC=${CC:-clang}
TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cudnn-fft-causal-bwd.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM
CUDNN_DIR=$(CDPATH= cd -- "$(dirname -- "$CUDNN_LIBRARY")" && pwd -P)
CUFFT_DIR=$(CDPATH= cd -- "$(dirname -- "$CUFFT_LIBRARY")" && pwd -P)
CUDART_DIR=$(CDPATH= cd -- "$(dirname -- "$CUDART_LIBRARY")" && pwd -P)

test -f "$CUDNN_INCLUDE_DIR/cudnn.h"
test -f "$CUDNN_INCLUDE_DIR/cudnn_subquadratic_ops.h"
test -f "$FFT_CUBIN"
"$CC" -std=c11 -O2 -Wall -Wextra \
    -I "$CUDNN_INCLUDE_DIR" -I "$CUDA_INCLUDE_DIR" \
    "$SCRIPT_DIR/cudnn_fft_causal_conv1d_backward_official_abi.c" -fsyntax-only
"$CC" -std=c11 -O2 -Wall -Wextra \
    -I "$CUDNN_INCLUDE_DIR" -I "$CUDA_INCLUDE_DIR" -I "$CUDA_DIR" \
    "$SCRIPT_DIR/cudnn_fft_causal_conv1d_backward_gpu.c" \
    "$CUDNN_LIBRARY" "$CUFFT_LIBRARY" "$CUDART_LIBRARY" -lm \
    -Wl,-rpath,"$CUDNN_DIR" -Wl,-rpath,"$CUFFT_DIR" \
    -Wl,-rpath,"$CUDART_DIR" -o "$TEMP_DIR/cudnn_fft_causal_conv1d_backward_gpu"

DYLD_LIBRARY_PATH="$CUDNN_DIR:$CUFFT_DIR:$CUDART_DIR${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}" \
    NVK_CUDNN_FFT_CAUSAL_CONV1D_BWD_CUBIN="$FFT_CUBIN" \
    "$TEMP_DIR/cudnn_fft_causal_conv1d_backward_gpu"
