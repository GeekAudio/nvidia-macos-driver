#!/bin/sh
set -eu

if [ "$#" -ne 7 ]; then
    echo "usage: $0 <official-cusolver> <official-cublas> <cuda-runtime> <cuda-headers> <cuda-crt> <cuda-cccl> <cuda-aux>" >&2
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
CUDA_AUX=$7
CC=${CC:-clang}
TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-gesvd-static.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM

"$CC" -std=c11 -fsyntax-only \
    -I "$OFFICIAL_CUSOLVER" -I "$OFFICIAL_CUBLAS" -I "$OFFICIAL_CUBLAS/include" \
    -I "$CUDA_RUNTIME" -I "$CUDA_HEADERS" -I "$CUDA_CRT" \
    -I "$CUDA_CCCL" -I "$CUDA_AUX" \
    "$SCRIPT_DIR/cusolver_gesvd_official_abi.c"
"$CC" -std=c11 -fsyntax-only -DNVK_GESVD_USE_LOCAL_HEADER=1 \
    -I "$CUDA_DIR/include" "$SCRIPT_DIR/cusolver_gesvd_official_abi.c"

"$CC" -std=c11 -Wall -Wextra -Werror -fsyntax-only \
    -I "$CUDA_DIR" -I "$CUDA_DIR/include" "$CUDA_DIR/cusolver_api.c"
"$CC" -std=c11 -Wall -Wextra -Werror -c \
    -I "$CUDA_DIR" -I "$CUDA_DIR/include" \
    "$CUDA_DIR/cusolver_api.c" -o "$TEMP_DIR/cusolver_api.o"
for symbol in cusolverDnSgesvd_bufferSize cusolverDnDgesvd_bufferSize \
              cusolverDnSgesvd cusolverDnDgesvd; do
    nm -g "$TEMP_DIR/cusolver_api.o" | grep -Eq "[[:space:]]_?$symbol\$"
done

"$CC" -std=c11 -Wall -Wextra -Werror -fsyntax-only \
    -I "$CUDA_DIR/include" "$SCRIPT_DIR/cusolver_gesvd_gpu.c"
python3 "$SCRIPT_DIR/cusolver_gesvd_oracle.py"
for entry in nvk_cusolver_sgesvd nvk_cusolver_dgesvd; do
    python3 "$CUDA_DIR/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 88 \
        --ptx "$CUDA_DIR/kernels/cusolver/gesvd.ptx" \
        --cubin "$CUDA_DIR/kernels/cusolver/gesvd.sm_86.cubin"
done

echo "S/D gesvd official ABI, host exports, source oracle and cubin ABI passed"
echo "GPU fixture source compiled only; no GPU was run"
