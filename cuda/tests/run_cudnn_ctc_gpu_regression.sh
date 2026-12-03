#!/bin/sh
set -eu

if [ "$#" -ne 3 ]; then
    echo "usage: $0 <cudnn-library> <cudart-library> <ctc-cubin>" >&2
    exit 2
fi

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
CUDA_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd -P)
CUDNN_LIBRARY=$1
CUDART_LIBRARY=$2
CTC_CUBIN=$3
CC=${CC:-clang}
TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cudnn-ctc-gpu.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM
CUDNN_DIR=$(CDPATH= cd -- "$(dirname -- "$CUDNN_LIBRARY")" && pwd -P)
CUDART_DIR=$(CDPATH= cd -- "$(dirname -- "$CUDART_LIBRARY")" && pwd -P)

"$CC" -std=c11 -O2 -Wall -Wextra \
    -I "$CUDA_DIR/include" -I "$SCRIPT_DIR" \
    "$SCRIPT_DIR/cudnn_ctc_gpu_regression.c" \
    "$CUDNN_LIBRARY" "$CUDART_LIBRARY" -lm \
    -Wl,-rpath,"$CUDNN_DIR" -Wl,-rpath,"$CUDART_DIR" \
    -o "$TEMP_DIR/cudnn_ctc_gpu_regression"

DYLD_LIBRARY_PATH="$CUDNN_DIR:$CUDART_DIR${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}" \
    NVK_CUDNN_CTC_CUBIN="$CTC_CUBIN" \
    "$TEMP_DIR/cudnn_ctc_gpu_regression"
