#!/bin/sh
set -eu

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
    echo "usage: $0 <official-cudnn-include-dir> [cuda-include-dir]" >&2
    exit 2
fi

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
CUDA_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd -P)
CUDNN_INCLUDE_DIR=$1
CUDA_INCLUDE_DIR=${2:-"$CUDA_DIR/include"}
CC=${CC:-clang}
TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cudnn-causal-official-abi.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM

test -f "$CUDNN_INCLUDE_DIR/cudnn.h"
test -f "$CUDNN_INCLUDE_DIR/cudnn_subquadratic_ops.h"
"$CC" -std=c11 -Wall -Wextra -Werror -fsyntax-only \
    -I "$CUDNN_INCLUDE_DIR" -I "$CUDA_INCLUDE_DIR" \
    "$SCRIPT_DIR/cudnn_causal_conv1d_official_abi.c"
"$CC" -std=c11 -O2 -Wall -Wextra -Werror \
    -I "$CUDNN_INCLUDE_DIR" -I "$CUDA_INCLUDE_DIR" \
    -c "$SCRIPT_DIR/cudnn_causal_conv1d_gpu_regression.c" \
    -o "$TEMP_DIR/cudnn_causal_conv1d_gpu_regression.o"
"$CC" -std=c11 -O2 -Wall -Wextra -Werror \
    -I "$CUDNN_INCLUDE_DIR" -I "$CUDA_INCLUDE_DIR" \
    -c "$SCRIPT_DIR/cudnn_causal_conv1d_nwh_gpu_regression.c" \
    -o "$TEMP_DIR/cudnn_causal_conv1d_nwh_gpu_regression.o"
echo "official cuDNN 9.28.1 NHW and NWH GPU regression sources compiled; no GPU was used"
