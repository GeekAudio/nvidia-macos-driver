#!/bin/sh
set -eu

if [ "$#" -ne 6 ]; then
    echo "usage: $0 <official-cusolver> <official-cublas> <cuda-runtime> <cuda-headers> <cuda-crt> <cuda-cccl>" >&2
    exit 2
fi

SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
CUDA_DIR=$(CDPATH='' cd -- "$SCRIPT_DIR/.." && pwd -P)
REPO_ROOT=$(CDPATH='' cd -- "$CUDA_DIR/.." && pwd -P)
OFFICIAL_CUSOLVER=$1
OFFICIAL_CUBLAS=$2
CUDA_RUNTIME=$3
CUDA_HEADERS=$4
CUDA_CRT=$5
CUDA_CCCL=$6
CC=${CC:-clang}
VULKAN_HEADERS=${VULKAN_HEADERS:-"$HOME/Vulkan-Headers/include"}
TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cusolver-gesvdj.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM

"$CC" -std=c11 -Wall -Wextra -Werror -fsyntax-only \
    -I "$OFFICIAL_CUSOLVER" -I "$OFFICIAL_CUBLAS" \
    -I "$CUDA_RUNTIME" -I "$CUDA_HEADERS" -I "$CUDA_CRT" \
    -I "$CUDA_CCCL" "$SCRIPT_DIR/cusolver_gesvdj_official_abi.c"
"$CC" -std=c11 -Wall -Wextra -Werror -fsyntax-only \
    -DNVK_CUSOLVER_GESVDJ_USE_LOCAL_HEADER=1 -I "$CUDA_DIR/include" \
    "$SCRIPT_DIR/cusolver_gesvdj_official_abi.c"

"$CC" -std=c11 -Wall -Wextra -Werror -fsyntax-only \
    -I "$REPO_ROOT" -I "$CUDA_DIR/include" -I "$VULKAN_HEADERS" \
    "$CUDA_DIR/cusolver_api.c"
"$CC" -std=c11 -Wall -Wextra -Werror -c \
    -I "$REPO_ROOT" -I "$CUDA_DIR/include" -I "$VULKAN_HEADERS" \
    "$CUDA_DIR/cusolver_api.c" -o "$TEMP_DIR/cusolver_api.o"
for symbol in cusolverDnCreateGesvdjInfo cusolverDnDestroyGesvdjInfo \
              cusolverDnXgesvdjSetTolerance cusolverDnXgesvdjSetMaxSweeps \
              cusolverDnXgesvdjSetSortEig cusolverDnXgesvdjGetResidual \
              cusolverDnXgesvdjGetSweeps \
              cusolverDnSgesvdj_bufferSize cusolverDnDgesvdj_bufferSize \
              cusolverDnCgesvdj_bufferSize cusolverDnZgesvdj_bufferSize \
              cusolverDnSgesvdj cusolverDnDgesvdj cusolverDnCgesvdj cusolverDnZgesvdj \
              cusolverDnSgesvdjBatched_bufferSize \
              cusolverDnDgesvdjBatched_bufferSize \
              cusolverDnCgesvdjBatched_bufferSize \
              cusolverDnZgesvdjBatched_bufferSize \
              cusolverDnSgesvdjBatched cusolverDnDgesvdjBatched \
              cusolverDnCgesvdjBatched cusolverDnZgesvdjBatched; do
    nm -g "$TEMP_DIR/cusolver_api.o" | grep -Eq "[[:space:]]_?$symbol\$"
done

"$CC" -std=c11 -Wall -Wextra -Werror -fsyntax-only \
    -I "$CUDA_DIR/include" "$SCRIPT_DIR/cusolver_gesvdj_gpu.c"
python3 "$SCRIPT_DIR/cusolver_gesvdj_oracle_test.py"

PTXJIT=${PTXJIT:-"$CUDA_DIR/build/ptxjit"}
NVJITLINK=${NVJITLINK:-"$CUDA_DIR/build/nvvm-probe/libnvJitLink.so.12"}
PTXJIT="$PTXJIT" NVJITLINK="$NVJITLINK" \
    "$CUDA_DIR/kernels/cusolver/rebuild-gesvdj.sh"

echo "S/D/C/Z gesvdj, gesvdjBatched, official ABI, host symbols and CPU oracle passed"
echo "GPU fixture source compiled only; no GPU was run"
