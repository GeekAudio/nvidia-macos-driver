#!/bin/sh
set -eu

if [ "$#" -gt 3 ]; then
    echo "usage: $0 [official-cudnn-include [cuda-runtime-include [cuda-crt-include]]]" >&2
    exit 2
fi

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
CUDA_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd -P)
SOURCE_INCLUDE=${NVK_SOURCE_INCLUDE:-$CUDA_DIR}
CC=${CC:-clang}
BUILD_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cudnn-rnn-tanh-fixture.XXXXXX")
trap 'rm -rf "$BUILD_DIR"' EXIT HUP INT TERM

OFFICIAL_INCLUDE=${1:-"$CUDA_DIR/build/official-headers/cudnn/include"}
CUDA_RUNTIME_INCLUDE=${2:-"$CUDA_DIR/build/official-headers/nvidia-cuda-runtime-cu12-12.9.79/nvidia/cuda_runtime/include"}
CUDA_CRT_INCLUDE=${3:-"$CUDA_DIR/build/official-headers/nvidia-cuda-nvcc-cu12-12.9.86/nvidia/cuda_nvcc/include"}

"$CC" -std=c11 -O2 -Wall -Wextra -Werror -I "$SCRIPT_DIR" \
    "$SCRIPT_DIR/cudnn_rnn_tanh_f32_oracle.c" \
    "$SCRIPT_DIR/cudnn_rnn_tanh_f32_oracle_test.c" -lm \
    -o "$BUILD_DIR/rnn-tanh-oracle"
"$BUILD_DIR/rnn-tanh-oracle"

"$CC" -std=c11 -fsyntax-only -Wall -Wextra -Werror \
    -DNVK_RNN_ABI_REQUIRE_OFFICIAL_VERSION=1 \
    -I "$OFFICIAL_INCLUDE" -I "$CUDA_RUNTIME_INCLUDE" \
    -I "$CUDA_CRT_INCLUDE" \
    "$SCRIPT_DIR/cudnn_rnn_tanh_f32_official_abi.c"
"$CC" -std=c11 -fsyntax-only -Wall -Wextra -Werror \
    -I "$CUDA_DIR/include" -I "$SOURCE_INCLUDE/include" \
    "$SCRIPT_DIR/cudnn_rnn_tanh_f32_official_abi.c"
"$CC" -std=c11 -fsyntax-only -Wall -Wextra -Werror \
    -I "$CUDA_DIR/include" -I "$SOURCE_INCLUDE/include" \
    -I "$SOURCE_INCLUDE" \
    "$CUDA_DIR/cudnn_rnn_execute.c"
"$CC" -std=c11 -fsyntax-only -Wall -Wextra -Werror \
    -I "$CUDA_DIR/include" -I "$SOURCE_INCLUDE/include" \
    -I "$SCRIPT_DIR" \
    "$SCRIPT_DIR/cudnn_rnn_tanh_f32_cuda.c"

python3 "$CUDA_DIR/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_rnn_tanh_init_f32_v1 --parameter-size 48 \
    --ptx "$CUDA_DIR/kernels/cudnn/rnn_tanh_f32.ptx" \
    --cubin "$CUDA_DIR/kernels/cudnn/rnn_tanh_f32.sm_86.cubin"
python3 "$CUDA_DIR/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_rnn_tanh_step_f32_v1 --parameter-size 80 \
    --ptx "$CUDA_DIR/kernels/cudnn/rnn_tanh_f32.ptx" \
    --cubin "$CUDA_DIR/kernels/cudnn/rnn_tanh_f32.sm_86.cubin"
if grep -Eq '(^|[[:space:]])\.local([[:space:]]|$)|%SP' \
    "$CUDA_DIR/kernels/cudnn/rnn_tanh_f32.ptx"; then
    echo "RNN TANH PTX unexpectedly uses local stack storage" >&2
    exit 1
fi

echo "RNN vanilla TANH FP32 official ABI, host source, CPU oracle, PTX and cubin fixtures passed"
