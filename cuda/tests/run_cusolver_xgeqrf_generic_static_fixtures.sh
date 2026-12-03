#!/bin/sh
set -eu

if [ "$#" -lt 3 ] || [ "$#" -gt 5 ]; then
    echo "usage: $0 <official-cusolver-include> <official-cublas-include> <cuda-runtime-include> [cuda-crt-include] [cuda-cccl-include]" >&2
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
TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-xgeqrf.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM

"$CC" -std=c11 -fsyntax-only \
    -I "$OFFICIAL_CUSOLVER_INCLUDE" -I "$OFFICIAL_CUBLAS_INCLUDE" \
    -I "$CUDA_RUNTIME_INCLUDE" -I "$CUDA_CRT_INCLUDE" \
    -I "$CUDA_CCCL_INCLUDE" \
    "$SCRIPT_DIR/cusolver_xgeqrf_generic_official_abi.c"
"$CC" -std=c11 -fsyntax-only -DNVK_XGEQRF_USE_LOCAL_HEADER=1 \
    -I "$CUDA_DIR/include" \
    "$SCRIPT_DIR/cusolver_xgeqrf_generic_official_abi.c"

"$CC" -std=c11 -Wall -Wextra -Werror -fsyntax-only \
    -I "$CUDA_DIR" -I "$CUDA_DIR/include" \
    "$CUDA_DIR/cusolver_api.c"
"$CC" -std=c11 -Wall -Wextra -Werror -c \
    -I "$CUDA_DIR" -I "$CUDA_DIR/include" \
    "$CUDA_DIR/cusolver_api.c" -o "$TEMP_DIR/cusolver_api.o"
nm -g "$TEMP_DIR/cusolver_api.o" | \
    grep -Eq '[[:space:]]_?cusolverDnXgeqrf_bufferSize$'
nm -g "$TEMP_DIR/cusolver_api.o" | \
    grep -Eq '[[:space:]]_?cusolverDnXgeqrf$'
echo "Xgeqrf host object exports both generic entry points"
"$CC" -std=c11 -Wall -Wextra -Werror -fsyntax-only \
    -I "$CUDA_DIR/include" -I "$SCRIPT_DIR" \
    "$SCRIPT_DIR/cusolver_xgeqrf_generic_gpu.c"
"$CC" -std=c11 -Wall -Wextra -Werror \
    -I "$SCRIPT_DIR" \
    "$SCRIPT_DIR/cusolver_xgeqrf_generic_oracle.c" \
    "$SCRIPT_DIR/cusolver_xgeqrf_generic_oracle_test.c" -lm \
    -o "$TEMP_DIR/xgeqrf_cpu_oracle"
"$TEMP_DIR/xgeqrf_cpu_oracle"

python3 "$CUDA_DIR/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cusolver_sgeqrf --parameter-size 40 \
    --ptx "$CUDA_DIR/kernels/cusolver/geqrf.ptx" \
    --cubin "$CUDA_DIR/kernels/cusolver/geqrf.sm_86.cubin"
python3 "$CUDA_DIR/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cusolver_dgeqrf --parameter-size 40 \
    --ptx "$CUDA_DIR/kernels/cusolver/geqrf.ptx" \
    --cubin "$CUDA_DIR/kernels/cusolver/geqrf.sm_86.cubin"

echo "Xgeqrf official ABI, local host API, CPU oracle and static GPU entries passed"
echo "GPU regression source compiled only; no GPU was run"
