#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/../../.." && pwd)
OUTPUT=${1:-"$SCRIPT_DIR/fft_kernels.ptx"}

NVPTX_ISA=71 "$REPO_ROOT/cuda/kernels/compile-cu-sm86-ptx.sh" \
    "$SCRIPT_DIR/fft_kernels.cu" "$OUTPUT" \
    -I "$SCRIPT_DIR" \
    -D__device__='__attribute__((device))' \
    -include __clang_cuda_builtin_vars.h \
    -Xclang -target-feature -Xclang +ptx71
