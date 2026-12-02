#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
REPO_ROOT=$(CDPATH='' cd -- "$SCRIPT_DIR/../../.." && pwd -P)
OUTPUT=${1:-"$SCRIPT_DIR/pointwise_f32.ptx"}

"$REPO_ROOT/cuda/kernels/compile-cu-sm86-ptx.sh" \
    "$SCRIPT_DIR/pointwise_f32.cu" "$OUTPUT" \
    -D__device__='__attribute__((device))' \
    -include __clang_cuda_builtin_vars.h
