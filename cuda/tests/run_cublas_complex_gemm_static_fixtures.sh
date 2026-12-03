#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
REPO_ROOT=$(CDPATH='' cd -- "$SCRIPT_DIR/../.." && pwd -P)
CLANG=${CLANG:-clang}

"$CLANG" -std=gnu11 -Wall -Wextra -Werror -fsyntax-only \
    -I "$REPO_ROOT/cuda/include" "$SCRIPT_DIR/cublas_complex_gemm_abi.c"
"$CLANG" -std=gnu11 -Wall -Wextra -Werror -fsyntax-only \
    -I "$REPO_ROOT/cuda/include" "$SCRIPT_DIR/cublas_complex_gemm_gpu.c"
echo "PASS cuBLAS complex GEMM official ABI and GPU fixture syntax"
