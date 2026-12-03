#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
REPO_ROOT=$(CDPATH='' cd -- "$SCRIPT_DIR/../.." && pwd -P)
CC=${CC:-clang}
if [ "$#" -ne 6 ]; then
    echo "usage: $0 <official-cusolver> <official-cublas> <cuda-runtime> <cuda-crt> <cuda-cccl> <cuda-aux>" >&2
    exit 2
fi
OFFICIAL_CUSOLVER=$1
OFFICIAL_CUBLAS=$2
CUDA_RUNTIME=$3
CUDA_CRT=$4
CUDA_CCCL=$5
CUDA_AUX=$6
TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cusolver-complex-gesvd.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM

"$CC" -fsyntax-only -std=c11 -Wall -Wextra -Werror \
    -I "$OFFICIAL_CUSOLVER" -I "$OFFICIAL_CUBLAS/include" \
    -I "$OFFICIAL_CUBLAS" -I "$CUDA_RUNTIME" -I "$CUDA_CRT" \
    -I "$CUDA_CCCL" -I "$CUDA_AUX" -I "$REPO_ROOT/cuda/kernels/cusolver" \
    "$SCRIPT_DIR/cusolver_complex_gesvd_official_abi.c"
"$CC" -fsyntax-only -std=c11 -Wall -Wextra -Werror \
    -DNVK_COMPLEX_GESVD_USE_LOCAL_HEADER \
    -I "$REPO_ROOT/cuda/include" -I "$REPO_ROOT/cuda/kernels/cusolver" \
    "$SCRIPT_DIR/cusolver_complex_gesvd_official_abi.c"

"$CC" -fsyntax-only -std=gnu11 -Wall -Wextra -Werror \
    -I "$REPO_ROOT/cuda/include" "$SCRIPT_DIR/cusolver_complex_gesvd_gpu.c"
"$CC" -fsyntax-only -std=gnu11 -Wall -Wextra -Werror \
    -I "$REPO_ROOT/cuda/include" -I "$REPO_ROOT/cuda/kernels/cusolver" \
    -I "$REPO_ROOT/cuda" -I "$REPO_ROOT/cuda/dlss" \
    "$REPO_ROOT/cuda/cusolver_api.c"
"$CC" -c -std=gnu11 -Wall -Wextra -Werror \
    -I "$REPO_ROOT/cuda/include" -I "$REPO_ROOT/cuda/kernels/cusolver" \
    -I "$REPO_ROOT/cuda" -I "$REPO_ROOT/cuda/dlss" \
    "$REPO_ROOT/cuda/cusolver_api.c" -o "$TEMP_DIR/cusolver_api.o"
for symbol in cusolverDnCgesvd_bufferSize cusolverDnZgesvd_bufferSize \
              cusolverDnCgesvd cusolverDnZgesvd; do
    nm -g "$TEMP_DIR/cusolver_api.o" | grep -Eq "[[:space:]]_?$symbol\$"
done

python3 "$SCRIPT_DIR/cusolver_complex_gesvd_oracle.py"
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cusolver_cgesvd --parameter-size 88 \
    --ptx "$REPO_ROOT/cuda/kernels/cusolver/complex_gesvd.ptx" \
    --cubin "$REPO_ROOT/cuda/kernels/cusolver/complex_gesvd.sm_86.cubin"
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cusolver_zgesvd --parameter-size 88 \
    --ptx "$REPO_ROOT/cuda/kernels/cusolver/complex_gesvd.ptx" \
    --cubin "$REPO_ROOT/cuda/kernels/cusolver/complex_gesvd.sm_86.cubin"
echo "Official/local ABI, host source, CPU oracle and sm_86 image passed"
echo "GPU fixture source compiled only; no GPU was run"
