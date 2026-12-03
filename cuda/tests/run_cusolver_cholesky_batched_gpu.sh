#!/bin/sh
set -eu

if [ "$#" -ne 3 ]; then
    echo "usage: $0 <libcusolver.dylib> <libcudart.dylib> <cholesky.sm_86.cubin>" >&2
    exit 2
fi

SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
CUDA_DIR=$(CDPATH='' cd -- "$SCRIPT_DIR/.." && pwd -P)
CC=${CC:-clang}
CUSOLVER_LIBRARY=$1
CUDART_LIBRARY=$2
CHOLESKY_CUBIN=$3
TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cusolver-batched-gpu.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM

"$CC" -std=c11 -O2 -Wall -Wextra \
    -I "$CUDA_DIR/include" -I "$SCRIPT_DIR" \
    "$SCRIPT_DIR/cusolver_cholesky_batched_gpu.c" \
    "$SCRIPT_DIR/cusolver_cholesky_batched_oracle.c" \
    "$CUSOLVER_LIBRARY" "$CUDART_LIBRARY" \
    -o "$TEMP_DIR/cusolver_cholesky_batched_gpu"

DYLD_LIBRARY_PATH="$(dirname -- "$CUSOLVER_LIBRARY"):$(dirname -- "$CUDART_LIBRARY"):${DYLD_LIBRARY_PATH:-}" \
NVK_CUSOLVER_CUBIN="$CHOLESKY_CUBIN" \
    "$TEMP_DIR/cusolver_cholesky_batched_gpu"
