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
TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-complex-unmqr.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM

"$CC" -std=c11 -Wall -Wextra -Werror -fsyntax-only \
    -I "$OFFICIAL_CUSOLVER" -I "$OFFICIAL_CUBLAS" \
    -I "$CUDA_RUNTIME" -I "$CUDA_HEADERS" -I "$CUDA_CRT" \
    -I "$CUDA_CCCL" \
    "$SCRIPT_DIR/cusolver_complex_unmqr_official_abi.c"
"$CC" -std=c11 -Wall -Wextra -Werror -fsyntax-only \
    -DNVK_COMPLEX_UNMQR_USE_LOCAL_HEADER=1 -I "$CUDA_DIR/include" \
    "$SCRIPT_DIR/cusolver_complex_unmqr_official_abi.c"

"$CC" -std=c11 -Wall -Wextra -Werror -fsyntax-only \
    -I "$CUDA_DIR" -I "$CUDA_DIR/include" "$CUDA_DIR/cusolver_api.c"
"$CC" -std=c11 -Wall -Wextra -Werror -c \
    -I "$CUDA_DIR" -I "$CUDA_DIR/include" \
    "$CUDA_DIR/cusolver_api.c" -o "$TEMP_DIR/cusolver_api.o"
for symbol in cusolverDnCunmqr_bufferSize cusolverDnZunmqr_bufferSize \
              cusolverDnCunmqr cusolverDnZunmqr; do
    nm -g "$TEMP_DIR/cusolver_api.o" | grep -Eq "[[:space:]]_?$symbol\$"
done

"$CC" -std=c11 -Wall -Wextra -Werror -fsyntax-only \
    -I "$CUDA_DIR/include" -I "$SCRIPT_DIR" \
    "$SCRIPT_DIR/cusolver_complex_unmqr_gpu.c"
"$CC" -std=c11 -Wall -Wextra -Werror -c \
    -I "$CUDA_DIR/include" -I "$SCRIPT_DIR" \
    "$SCRIPT_DIR/cusolver_complex_unmqr_oracle.c" \
    -o "$TEMP_DIR/complex_unmqr_oracle.o"
"$CC" -std=c11 -Wall -Wextra -Werror \
    -I "$CUDA_DIR/include" -I "$SCRIPT_DIR" \
    "$SCRIPT_DIR/cusolver_complex_unmqr_oracle.c" \
    "$SCRIPT_DIR/cusolver_complex_unmqr_oracle_test.c" \
    "$SCRIPT_DIR/cusolver_complex_geqrf_oracle.c" -lm \
    -o "$TEMP_DIR/complex_unmqr_cpu_oracle"
"$TEMP_DIR/complex_unmqr_cpu_oracle"

python3 "$CUDA_DIR/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cusolver_cunmqr --parameter-size 64 \
    --ptx "$CUDA_DIR/kernels/cusolver/complex_unmqr.ptx" \
    --cubin "$CUDA_DIR/kernels/cusolver/complex_unmqr.sm_86.cubin"
python3 "$CUDA_DIR/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cusolver_zunmqr --parameter-size 64 \
    --ptx "$CUDA_DIR/kernels/cusolver/complex_unmqr.ptx" \
    --cubin "$CUDA_DIR/kernels/cusolver/complex_unmqr.sm_86.cubin"

echo "complex C/Z UNMQR official ABI, exported symbols, CPU oracle and static sm_86 entries passed"
echo "GPU fixture source compiled only; no GPU was run"
