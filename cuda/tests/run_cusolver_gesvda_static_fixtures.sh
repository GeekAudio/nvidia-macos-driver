#!/bin/sh
set -eu

if [ "$#" -ne 6 ]; then
    echo "usage: $0 <official-cusolver> <official-cublas> <cuda-runtime> <cuda-toolkit> <cuda-crt> <cuda-cccl>" >&2
    exit 2
fi

SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
CUDA_DIR=$(CDPATH='' cd -- "$SCRIPT_DIR/.." && pwd -P)
OFFICIAL_CUSOLVER=$1
OFFICIAL_CUBLAS=$2
CUDA_RUNTIME=$3
CUDA_TOOLKIT=$4
CUDA_CRT=$5
CUDA_CCCL=$6
CC=${CC:-clang}
TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cusolver-gesvda.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM

"$CC" -std=c11 -Wall -Wextra -Werror -fsyntax-only \
    -I "$OFFICIAL_CUSOLVER" -I "$OFFICIAL_CUBLAS" \
    -I "$CUDA_RUNTIME" -I "$CUDA_TOOLKIT" -I "$CUDA_CRT" \
    -I "$CUDA_CCCL" "$SCRIPT_DIR/cusolver_gesvda_official_abi.c"
"$CC" -std=c11 -Wall -Wextra -Werror -fsyntax-only \
    -DNVK_CUSOLVER_GESVDA_USE_LOCAL_HEADER=1 -I "$CUDA_DIR/include" \
    "$SCRIPT_DIR/cusolver_gesvda_official_abi.c"
"$CC" -std=c11 -Wall -Wextra -Werror -fsyntax-only \
    -I "$CUDA_DIR" -I "$CUDA_DIR/include" "$CUDA_DIR/cusolver_api.c"
"$CC" -std=c11 -Wall -Wextra -Werror -fsyntax-only \
    -I "$CUDA_DIR/include" "$SCRIPT_DIR/cusolver_gesvda_gpu.c"
"$CC" -std=c11 -Wall -Wextra -Werror -c \
    -I "$CUDA_DIR" -I "$CUDA_DIR/include" \
    "$CUDA_DIR/cusolver_api.c" -o "$TEMP_DIR/cusolver_api.o"
for symbol in \
    cusolverDnSgesvdaStridedBatched_bufferSize \
    cusolverDnDgesvdaStridedBatched_bufferSize \
    cusolverDnCgesvdaStridedBatched_bufferSize \
    cusolverDnZgesvdaStridedBatched_bufferSize \
    cusolverDnSgesvdaStridedBatched cusolverDnDgesvdaStridedBatched \
    cusolverDnCgesvdaStridedBatched cusolverDnZgesvdaStridedBatched; do
    nm -g "$TEMP_DIR/cusolver_api.o" | grep -Eq "[[:space:]]_?$symbol\$"
done

"$CC" -std=c11 -Wall -Wextra -Werror -I "$CUDA_DIR/include" \
    -I "$SCRIPT_DIR" "$SCRIPT_DIR/cusolver_gesvda_oracle.c" \
    "$SCRIPT_DIR/cusolver_eigen_oracle.c" \
    "$SCRIPT_DIR/cusolver_gesvda_oracle_test.c" -lm \
    -o "$TEMP_DIR/cusolver_gesvda_oracle_test"
"$TEMP_DIR/cusolver_gesvda_oracle_test"

PTXJIT=${PTXJIT:-"$CUDA_DIR/build/ptxjit"}
NVJITLINK=${NVJITLINK:-"$CUDA_DIR/build/nvvm-probe/libnvJitLink.so.12"}
PTXJIT="$PTXJIT" NVJITLINK="$NVJITLINK" \
    "$CUDA_DIR/kernels/cusolver/rebuild-gesvda.sh"

echo "S/D/C/Z official ABI, local ABI, host exports and CPU oracle passed"
echo "GPU fixture compiled; GPU execution was not requested"
