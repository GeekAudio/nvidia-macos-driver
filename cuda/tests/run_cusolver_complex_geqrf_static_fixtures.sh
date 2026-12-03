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
TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-complex-geqrf.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM

"$CC" -std=c11 -fsyntax-only \
    -I "$OFFICIAL_CUSOLVER" -I "$OFFICIAL_CUBLAS" \
    -I "$CUDA_RUNTIME" -I "$CUDA_HEADERS" -I "$CUDA_CRT" \
    -I "$CUDA_CCCL" \
    "$SCRIPT_DIR/cusolver_complex_geqrf_official_abi.c"
"$CC" -std=c11 -fsyntax-only -DNVK_COMPLEX_GEQRF_USE_LOCAL_HEADER=1 \
    -I "$CUDA_DIR/include" \
    "$SCRIPT_DIR/cusolver_complex_geqrf_official_abi.c"

"$CC" -std=c11 -Wall -Wextra -Werror -fsyntax-only \
    -I "$CUDA_DIR" -I "$CUDA_DIR/include" \
    "$CUDA_DIR/cusolver_api.c"
"$CC" -std=c11 -Wall -Wextra -Werror -c \
    -I "$CUDA_DIR" -I "$CUDA_DIR/include" \
    "$CUDA_DIR/cusolver_api.c" -o "$TEMP_DIR/cusolver_api.o"
for symbol in cusolverDnCgeqrf_bufferSize cusolverDnZgeqrf_bufferSize \
              cusolverDnCgeqrf cusolverDnZgeqrf cusolverDnXgeqrf_bufferSize \
              cusolverDnXgeqrf; do
    nm -g "$TEMP_DIR/cusolver_api.o" | \
        grep -Eq "[[:space:]]_?$symbol\$"
done

"$CC" -std=c11 -Wall -Wextra -Werror -fsyntax-only \
    -I "$CUDA_DIR/include" -I "$SCRIPT_DIR" \
    "$SCRIPT_DIR/cusolver_complex_geqrf_gpu.c"
"$CC" -std=c11 -Wall -Wextra -Werror \
    -I "$CUDA_DIR/include" -I "$SCRIPT_DIR" \
    "$SCRIPT_DIR/cusolver_complex_geqrf_oracle.c" \
    "$SCRIPT_DIR/cusolver_complex_geqrf_oracle_test.c" -lm \
    -o "$TEMP_DIR/complex_geqrf_cpu_oracle"
"$TEMP_DIR/complex_geqrf_cpu_oracle"

python3 "$CUDA_DIR/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cusolver_cgeqrf --parameter-size 40 \
    --ptx "$CUDA_DIR/kernels/cusolver/complex_geqrf.ptx" \
    --cubin "$CUDA_DIR/kernels/cusolver/complex_geqrf.sm_86.cubin"
python3 "$CUDA_DIR/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cusolver_zgeqrf --parameter-size 40 \
    --ptx "$CUDA_DIR/kernels/cusolver/complex_geqrf.ptx" \
    --cubin "$CUDA_DIR/kernels/cusolver/complex_geqrf.sm_86.cubin"
python3 "$CUDA_DIR/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cusolver_sgeqrf --parameter-size 40 \
    --ptx "$CUDA_DIR/kernels/cusolver/geqrf.ptx" \
    --cubin "$CUDA_DIR/kernels/cusolver/geqrf.sm_86.cubin"
python3 "$CUDA_DIR/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cusolver_dgeqrf --parameter-size 40 \
    --ptx "$CUDA_DIR/kernels/cusolver/geqrf.ptx" \
    --cubin "$CUDA_DIR/kernels/cusolver/geqrf.sm_86.cubin"

echo "complex C/Z QR official ABI, exported host symbols, CPU oracle and static cubin entries passed"
echo "GPU regression source compiled only; no GPU was run"
