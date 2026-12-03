#!/bin/sh
set -eu

if [ "$#" -ne 6 ]; then
    echo "usage: $0 <official-cusolver> <official-cublas> <cuda-runtime> <cuda-headers> <cuda-crt> <cuda-cccl>" >&2
    exit 2
fi

SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
CUDA_DIR=$(CDPATH='' cd -- "$SCRIPT_DIR/.." && pwd -P)
OFFICIAL_CUSOLVER=$1
OFFICIAL_CUBLAS=$2
CUDA_RUNTIME=$3
CUDA_HEADERS=$4
CUDA_CRT=$5
CUDA_CCCL=$6
CC=${CC:-clang}
TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cusolver-eigen.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM

"$CC" -std=c11 -Wall -Wextra -Werror -fsyntax-only \
    -I "$OFFICIAL_CUSOLVER" -I "$OFFICIAL_CUBLAS" \
    -I "$CUDA_RUNTIME" -I "$CUDA_HEADERS" -I "$CUDA_CRT" \
    -I "$CUDA_CCCL" "$SCRIPT_DIR/cusolver_eigen_official_abi.c"
"$CC" -std=c11 -Wall -Wextra -Werror -fsyntax-only \
    -I "$OFFICIAL_CUSOLVER" -I "$OFFICIAL_CUBLAS" \
    -I "$CUDA_RUNTIME" -I "$CUDA_HEADERS" -I "$CUDA_CRT" \
    -I "$CUDA_CCCL" "$SCRIPT_DIR/cusolver_syevj_official_abi.c"
"$CC" -std=c11 -Wall -Wextra -Werror -fsyntax-only \
    -DNVK_CUSOLVER_EIGEN_USE_LOCAL_HEADER=1 -I "$CUDA_DIR/include" \
    "$SCRIPT_DIR/cusolver_eigen_official_abi.c"
"$CC" -std=c11 -Wall -Wextra -Werror -fsyntax-only \
    -DNVK_CUSOLVER_SYEVJ_USE_LOCAL_HEADER=1 -I "$CUDA_DIR/include" \
    "$SCRIPT_DIR/cusolver_syevj_official_abi.c"
"$CC" -std=c11 -Wall -Wextra -Werror -fsyntax-only \
    -I "$CUDA_DIR" -I "$CUDA_DIR/include" "$CUDA_DIR/cusolver_api.c"
"$CC" -std=c11 -Wall -Wextra -Werror -c \
    -I "$CUDA_DIR" -I "$CUDA_DIR/include" \
    "$CUDA_DIR/cusolver_api.c" -o "$TEMP_DIR/cusolver_api.o"
for symbol in cusolverDnSsyevd_bufferSize cusolverDnDsyevd_bufferSize \
              cusolverDnCheevd_bufferSize cusolverDnZheevd_bufferSize \
              cusolverDnSsyevd cusolverDnDsyevd cusolverDnCheevd cusolverDnZheevd \
              cusolverDnXsyevd_bufferSize cusolverDnXsyevd; do
    nm -g "$TEMP_DIR/cusolver_api.o" | grep -Eq "[[:space:]]_?$symbol\$"
done
for symbol in cusolverDnCreateSyevjInfo cusolverDnDestroySyevjInfo \
              cusolverDnXsyevjSetTolerance cusolverDnXsyevjSetMaxSweeps \
              cusolverDnXsyevjSetSortEig cusolverDnXsyevjGetResidual \
              cusolverDnXsyevjGetSweeps \
              cusolverDnSsyevj_bufferSize cusolverDnDsyevj_bufferSize \
              cusolverDnCheevj_bufferSize cusolverDnZheevj_bufferSize \
              cusolverDnSsyevj cusolverDnDsyevj cusolverDnCheevj cusolverDnZheevj \
              cusolverDnSsyevjBatched_bufferSize \
              cusolverDnDsyevjBatched_bufferSize \
              cusolverDnCheevjBatched_bufferSize \
              cusolverDnZheevjBatched_bufferSize \
              cusolverDnSsyevjBatched cusolverDnDsyevjBatched \
              cusolverDnCheevjBatched cusolverDnZheevjBatched \
              cusolverDnXsyevBatched_bufferSize cusolverDnXsyevBatched; do
    nm -g "$TEMP_DIR/cusolver_api.o" | grep -Eq "[[:space:]]_?$symbol\$"
done
"$CC" -std=c11 -Wall -Wextra -Werror -fsyntax-only \
    -I "$CUDA_DIR/include" -I "$SCRIPT_DIR" \
    "$SCRIPT_DIR/cusolver_eigen_gpu.c"
"$CC" -std=c11 -Wall -Wextra -Werror -fsyntax-only \
    -I "$CUDA_DIR/include" -I "$SCRIPT_DIR" \
    "$SCRIPT_DIR/cusolver_syevj_gpu.c"
"$CC" -std=c11 -Wall -Wextra -Werror -I "$CUDA_DIR/include" \
    -I "$SCRIPT_DIR" "$SCRIPT_DIR/cusolver_eigen_oracle.c" \
    "$SCRIPT_DIR/cusolver_eigen_oracle_test.c" -lm \
    -o "$TEMP_DIR/cusolver_eigen_oracle_test"
"$TEMP_DIR/cusolver_eigen_oracle_test"
python3 "$SCRIPT_DIR/cusolver_syevj_oracle_test.py"

PTXJIT=${PTXJIT:-"$CUDA_DIR/build/ptxjit"}
NVJITLINK=${NVJITLINK:-"$CUDA_DIR/build/nvvm-probe/libnvJitLink.so.12"}
PTXJIT="$PTXJIT" NVJITLINK="$NVJITLINK" \
    "$CUDA_DIR/kernels/cusolver/rebuild-eigen.sh"

echo "S/D/C/Z EVD and Jacobi official ABI, local ABI, host source and CPU oracles passed"
echo "GPU fixture source compiled only; no GPU was run"
