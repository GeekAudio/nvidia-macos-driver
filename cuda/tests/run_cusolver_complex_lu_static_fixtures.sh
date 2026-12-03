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
TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-complex-lu.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM

"$CC" -std=c11 -Wall -Wextra -Werror -fsyntax-only \
    -I "$OFFICIAL_CUSOLVER" -I "$OFFICIAL_CUBLAS" \
    -I "$CUDA_RUNTIME" -I "$CUDA_HEADERS" -I "$CUDA_CRT" \
    -I "$CUDA_CCCL" "$SCRIPT_DIR/cusolver_complex_lu_official_abi.c"
"$CC" -std=c11 -Wall -Wextra -Werror -fsyntax-only \
    -DNVK_COMPLEX_LU_USE_LOCAL_HEADER=1 \
    "$SCRIPT_DIR/cusolver_complex_lu_official_abi.c"

"$CC" -std=c11 -Wall -Wextra -Werror -fsyntax-only \
    -I "$CUDA_DIR" -I "$CUDA_DIR/include" "$CUDA_DIR/cusolver_api.c"
"$CC" -std=c11 -Wall -Wextra -Werror -c \
    -I "$CUDA_DIR" -I "$CUDA_DIR/include" \
    "$CUDA_DIR/cusolver_api.c" -o "$TEMP_DIR/cusolver_api.o"
for symbol in cusolverDnCgetrf_bufferSize cusolverDnZgetrf_bufferSize \
              cusolverDnCgetrf cusolverDnZgetrf cusolverDnCgetrs cusolverDnZgetrs; do
    nm -g "$TEMP_DIR/cusolver_api.o" | grep -Eq "[[:space:]]_?$symbol\$"
done

"$CC" -std=c11 -Wall -Wextra -Werror -fsyntax-only \
    -I "$CUDA_DIR/include" -I "$SCRIPT_DIR" \
    "$SCRIPT_DIR/cusolver_complex_lu_gpu.c"
"$CC" -std=c11 -Wall -Wextra -Werror -c \
    -I "$CUDA_DIR/include" -I "$SCRIPT_DIR" \
    "$SCRIPT_DIR/cusolver_complex_lu_oracle.c" \
    -o "$TEMP_DIR/complex_lu_oracle.o"
"$CC" -std=c11 -Wall -Wextra -Werror \
    -I "$CUDA_DIR/include" -I "$SCRIPT_DIR" \
    "$SCRIPT_DIR/cusolver_complex_lu_oracle.c" \
    "$SCRIPT_DIR/cusolver_complex_lu_oracle_test.c" -lm \
    -o "$TEMP_DIR/complex_lu_cpu_oracle"
"$TEMP_DIR/complex_lu_cpu_oracle"

for entry in nvk_cusolver_cgetrf nvk_cusolver_zgetrf; do
    python3 "$CUDA_DIR/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 40 \
        --ptx "$CUDA_DIR/kernels/cusolver/lu.ptx" \
        --cubin "$CUDA_DIR/kernels/cusolver/lu.sm_86.cubin"
done
for entry in nvk_cusolver_cgetrs nvk_cusolver_zgetrs; do
    python3 "$CUDA_DIR/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 56 \
        --ptx "$CUDA_DIR/kernels/cusolver/lu.ptx" \
        --cubin "$CUDA_DIR/kernels/cusolver/lu.sm_86.cubin"
done

echo "complex C/Z getrf/getrs ABI, six exports, CPU oracle and static sm_86 entries passed"
echo "GPU fixture source compiled only; no GPU was run"
