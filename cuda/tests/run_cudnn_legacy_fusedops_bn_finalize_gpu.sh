#!/bin/sh
set -eu

if [ "$#" -lt 4 ] || [ "$#" -gt 5 ]; then
  echo "usage: $0 <official-cudnn-include> <cudnn-library> <cudart-library> <bn-finalize-cubin> [cuda-runtime-include]" >&2
  exit 2
fi

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
CUDA_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd -P)
CUDNN_INCLUDE_DIR=$1
CUDNN_LIBRARY=$2
CUDART_LIBRARY=$3
BN_FINALIZE_CUBIN=$4
CUDA_INCLUDE_DIR=${5:-${CUDA_INCLUDE_DIR:-"$CUDA_DIR/include"}}
CC=${CC:-clang}
TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cudnn-fusedops-bn-gpu.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM

test -f "$CUDNN_INCLUDE_DIR/cudnn.h"
test -f "$CUDNN_INCLUDE_DIR/cudnn_cnn.h"
test -f "$CUDA_INCLUDE_DIR/cuda_runtime_api.h"
test -f "$CUDNN_LIBRARY"
test -f "$CUDART_LIBRARY"
test -f "$BN_FINALIZE_CUBIN"

CUDNN_DIR=$(CDPATH= cd -- "$(dirname -- "$CUDNN_LIBRARY")" && pwd -P)
CUDART_DIR=$(CDPATH= cd -- "$(dirname -- "$CUDART_LIBRARY")" && pwd -P)

"$CC" -std=c11 -O2 -Wall -Wextra -Werror -Wno-deprecated-declarations \
  -I "$CUDNN_INCLUDE_DIR" -I "$CUDA_INCLUDE_DIR" \
  "$SCRIPT_DIR/cudnn_legacy_fusedops_bn_finalize_gpu.c" \
  "$CUDNN_LIBRARY" "$CUDART_LIBRARY" -lm \
  -Wl,-rpath,"$CUDNN_DIR" -Wl,-rpath,"$CUDART_DIR" \
  -o "$TEMP_DIR/cudnn_legacy_fusedops_bn_finalize_gpu"

DYLD_LIBRARY_PATH="$CUDNN_DIR:$CUDART_DIR${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}" \
  NVK_CUDNN_BN_FINALIZE_CUBIN="$BN_FINALIZE_CUBIN" \
  "$TEMP_DIR/cudnn_legacy_fusedops_bn_finalize_gpu"
