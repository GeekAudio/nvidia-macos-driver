#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
REPO_ROOT=$(CDPATH='' cd -- "$SCRIPT_DIR/../.." && pwd -P)
CLANG=${CLANG:-clang}
NM=${NM:-nm}
OFFICIAL_CUBLAS_INCLUDE=${OFFICIAL_CUBLAS_INCLUDE:-}
CUDA_RUNTIME_INCLUDE=${CUDA_RUNTIME_INCLUDE:-}
CUDA_CRT_INCLUDE=${CUDA_CRT_INCLUDE:-}
CCCL_INCLUDE=${CCCL_INCLUDE:-}
BUILD_DIR=${BUILD_DIR:-"$REPO_ROOT/cuda/build/cublas-gels-batched-host"}

for directory in "$OFFICIAL_CUBLAS_INCLUDE" "$CUDA_RUNTIME_INCLUDE" \
                 "$CUDA_CRT_INCLUDE" "$CCCL_INCLUDE"; do
    if [ -z "$directory" ] || [ ! -d "$directory" ]; then
        echo "set official cuBLAS, CUDA runtime, CUDA CRT and CCCL include paths" >&2
        exit 1
    fi
done
mkdir -p "$BUILD_DIR"
(
    cd "$BUILD_DIR"
    "$CLANG" -std=c11 -O2 -Wall -Wextra -Werror \
        -I "$OFFICIAL_CUBLAS_INCLUDE" -I "$CUDA_RUNTIME_INCLUDE" \
        -I "$CUDA_CRT_INCLUDE" -I "$CCCL_INCLUDE" \
        -I "$REPO_ROOT/cuda" -I "$SCRIPT_DIR" \
        -c "$REPO_ROOT/cuda/cublas_api.c" \
           "$SCRIPT_DIR/cublas_gels_batched_official_abi.c" \
           "$SCRIPT_DIR/cublas_gels_batched_gpu.c"
)
for symbol in cublasSgelsBatched cublasDgelsBatched \
              cublasCgelsBatched cublasZgelsBatched; do
    if ! "$NM" -gU "$BUILD_DIR/cublas_api.o" | grep -Fq "$symbol"; then
        echo "missing exported cuBLAS symbol: $symbol" >&2
        exit 1
    fi
done
echo "official S/D/C/Z batched GELS ABI objects compiled; all four symbols are present"
