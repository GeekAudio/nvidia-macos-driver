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
TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-complex-ungqr.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM

"$CC" -std=c11 -Wno-deprecated-declarations -fsyntax-only \
    -I "$OFFICIAL_CUSOLVER" -I "$OFFICIAL_CUBLAS" \
    -I "$CUDA_RUNTIME" -I "$CUDA_HEADERS" -I "$CUDA_CRT" \
    -I "$CUDA_CCCL" "$SCRIPT_DIR/cusolver_complex_ungqr_official_abi.c"
"$CC" -std=c11 -Wall -Wextra -Werror -DNVK_COMPLEX_UNGQR_USE_LOCAL_HEADER=1 \
    -I "$CUDA_DIR/include" -fsyntax-only \
    "$SCRIPT_DIR/cusolver_complex_ungqr_official_abi.c"

"$CC" -std=c11 -Wall -Wextra -Werror -fsyntax-only \
    -I "$CUDA_DIR" -I "$CUDA_DIR/include" "$CUDA_DIR/cusolver_api.c"
"$CC" -std=c11 -Wall -Wextra -Werror -c \
    -I "$CUDA_DIR" -I "$CUDA_DIR/include" "$CUDA_DIR/cusolver_api.c" \
    -o "$TEMP_DIR/cusolver_api.o"
for symbol in cusolverDnCungqr_bufferSize cusolverDnZungqr_bufferSize \
              cusolverDnCungqr cusolverDnZungqr; do
    nm -g "$TEMP_DIR/cusolver_api.o" | grep -Eq "[[:space:]]_?$symbol\$"
done

"$CC" -std=c11 -Wall -Wextra -Werror -fsyntax-only \
    -I "$CUDA_DIR/include" -I "$SCRIPT_DIR" \
    "$SCRIPT_DIR/cusolver_complex_ungqr_gpu.c"
"$CC" -std=c11 -Wall -Wextra -Werror -I "$CUDA_DIR/include" \
    -I "$SCRIPT_DIR" "$SCRIPT_DIR/cusolver_complex_geqrf_oracle.c" \
    "$SCRIPT_DIR/cusolver_complex_ungqr_oracle.c" \
    "$SCRIPT_DIR/cusolver_complex_ungqr_oracle_test.c" -lm \
    -o "$TEMP_DIR/complex_ungqr_cpu_oracle"
"$TEMP_DIR/complex_ungqr_cpu_oracle"

for entry in nvk_cusolver_cungqr_copy nvk_cusolver_zungqr_copy; do
    python3 "$CUDA_DIR/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 32 \
        --ptx "$CUDA_DIR/kernels/cusolver/complex_ungqr.ptx" \
        --cubin "$CUDA_DIR/kernels/cusolver/complex_ungqr.sm_86.cubin"
done
for entry in nvk_cusolver_cungqr nvk_cusolver_zungqr; do
    python3 "$CUDA_DIR/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 48 \
        --ptx "$CUDA_DIR/kernels/cusolver/complex_ungqr.ptx" \
        --cubin "$CUDA_DIR/kernels/cusolver/complex_ungqr.sm_86.cubin"
done

echo "complex C/Z UNGQR official ABI, local ABI, CPU oracle and cubin entries passed"
echo "GPU regression source compiled only; no GPU was run"
