#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
REPO_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd -P)
CLANG=${CLANG:-clang}
OFFICIAL_CUBLAS_INCLUDE=${OFFICIAL_CUBLAS_INCLUDE:-}
CUDA_RUNTIME_INCLUDE=${CUDA_RUNTIME_INCLUDE:-}
CUDA_CRT_INCLUDE=${CUDA_CRT_INCLUDE:-}
CCCL_INCLUDE=${CCCL_INCLUDE:-}
BUILD_DIR=${BUILD_DIR:-"$REPO_ROOT/cuda/build/cublas-lu-batched-host"}

for directory in "$OFFICIAL_CUBLAS_INCLUDE" "$CUDA_RUNTIME_INCLUDE" \
                 "$CUDA_CRT_INCLUDE" "$CCCL_INCLUDE"; do
    if [ -z "$directory" ] || [ ! -d "$directory" ]; then
        echo "set OFFICIAL_CUBLAS_INCLUDE, CUDA_RUNTIME_INCLUDE, CUDA_CRT_INCLUDE and CCCL_INCLUDE" >&2
        exit 1
    fi
done
mkdir -p "$BUILD_DIR"
(
    cd "$BUILD_DIR"
    "$CLANG" -std=c11 -O2 -Wall -Wextra \
        -I "$OFFICIAL_CUBLAS_INCLUDE" \
        -I "$CUDA_RUNTIME_INCLUDE" \
        -I "$CUDA_CRT_INCLUDE" \
        -I "$CCCL_INCLUDE" \
        -I "$REPO_ROOT/cuda" \
        -c "$REPO_ROOT/cuda/cublas_api.c" \
           "$SCRIPT_DIR/cublas_lu_batched_official_abi.c" \
           "$SCRIPT_DIR/cublas_lu_batched_gpu.c"
)

NM=${NM:-nm}
for symbol in cublasSgetrfBatched cublasDgetrfBatched \
              cublasCgetrfBatched cublasZgetrfBatched \
              cublasSgetrsBatched cublasDgetrsBatched \
              cublasCgetrsBatched cublasZgetrsBatched; do
    if ! "$NM" -gU "$BUILD_DIR/cublas_api.o" | grep -Fq "$symbol"; then
        echo "missing exported API symbol: $symbol" >&2
        exit 1
    fi
done
echo "official S/D/C/Z batched LU ABI objects compiled; all eight symbols are present"
