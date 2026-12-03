#!/bin/sh
set -eu

if [ "$#" -lt 3 ] || [ "$#" -gt 5 ]; then
    echo "usage: $0 <official-cusolver-include-dir> <official-cublas-include-dir> <cuda-runtime-include-dir> [cuda-crt-include-dir] [cuda-cccl-include-dir]" >&2
    exit 2
fi

SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
CUDA_DIR=$(CDPATH='' cd -- "$SCRIPT_DIR/.." && pwd -P)
OFFICIAL_CUSOLVER_INCLUDE=$1
OFFICIAL_CUBLAS_INCLUDE=$2
CUDA_RUNTIME_INCLUDE=$3
CUDA_CRT_INCLUDE=${4:-"$CUDA_RUNTIME_INCLUDE"}
CUDA_CCCL_INCLUDE=${5:-"$CUDA_RUNTIME_INCLUDE"}
CC=${CC:-clang}
TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cusolver-batched.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM

"$CC" -std=c11 -fsyntax-only \
    -I "$OFFICIAL_CUSOLVER_INCLUDE" -I "$OFFICIAL_CUBLAS_INCLUDE" \
    -I "$CUDA_RUNTIME_INCLUDE" -I "$CUDA_CCCL_INCLUDE" \
    -I "$CUDA_CRT_INCLUDE" \
    "$SCRIPT_DIR/cusolver_cholesky_batched_official_abi.c"
"$CC" -std=c11 -fsyntax-only -I "$CUDA_DIR/include" \
    "$SCRIPT_DIR/cusolver_cholesky_batched_official_abi.c"
"$CC" -std=c11 -Wall -Wextra -Werror -fsyntax-only \
    -I "$CUDA_DIR" -I "$CUDA_DIR/include" \
    "$CUDA_DIR/cusolver_api.c"
"$CC" -std=c11 -Wall -Wextra -Werror -fsyntax-only \
    -I "$CUDA_DIR/include" -I "$SCRIPT_DIR" \
    "$SCRIPT_DIR/cusolver_cholesky_batched_gpu.c"

"$CC" -std=c11 -O2 -Wall -Wextra -Werror \
    "$SCRIPT_DIR/cusolver_cholesky_batched_oracle.c" \
    "$SCRIPT_DIR/cusolver_cholesky_batched_oracle_test.c" -lm \
    -o "$TEMP_DIR/cusolver_cholesky_batched_oracle"
"$TEMP_DIR/cusolver_cholesky_batched_oracle"
echo "cuSOLVER batched Cholesky ABI fixtures passed against both header sets"
