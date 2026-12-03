#!/bin/sh
set -eu

if [ "$#" -gt 3 ]; then
    echo "usage: $0 [official-cudnn-include-dir [cuda-runtime-include-dir [cuda-crt-include-dir]]]" >&2
    exit 2
fi

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
CUDA_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd -P)
OFFICIAL_CUDNN_INCLUDE=${1:-"$CUDA_DIR/build/official-headers/cudnn/include"}
CUDA_RUNTIME_INCLUDE=${2:-"$CUDA_DIR/build/official-headers/nvidia-cuda-runtime-cu12-12.9.79/nvidia/cuda_runtime/include"}
CUDA_CRT_INCLUDE=${3:-"$CUDA_DIR/build/official-headers/nvidia-cuda-nvcc-cu12-12.9.86/nvidia/cuda_nvcc/include"}
CC=${CC:-clang}
TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cudnn-rnn-fixtures.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM

"$CC" -std=c11 -fsyntax-only -Wall -Wextra -Werror \
    -DNVK_RNN_ABI_REQUIRE_OFFICIAL_VERSION=1 \
    -I "$OFFICIAL_CUDNN_INCLUDE" -I "$CUDA_RUNTIME_INCLUDE" \
    -I "$CUDA_CRT_INCLUDE" "$SCRIPT_DIR/cudnn_rnn_lstm_f32_official_abi.c"
"$CC" -std=c11 -fsyntax-only -Wall -Wextra -Werror \
    -I "$CUDA_DIR/include" "$SCRIPT_DIR/cudnn_rnn_lstm_f32_official_abi.c"

"$CC" -std=c11 -fsyntax-only -Wall -Wextra -Werror \
    -I "$CUDA_DIR/include" -I "$CUDA_DIR" \
    "$CUDA_DIR/cudnn_rnn_execute.c"
"$CC" -std=c11 -fsyntax-only -Wall -Wextra -Werror \
    -I "$CUDA_DIR/include" -I "$CUDA_DIR" -I "$SCRIPT_DIR" \
    "$SCRIPT_DIR/cudnn_rnn_lstm_f32_cuda.c"

"$CC" -std=c11 -O2 -Wall -Wextra -Werror -I "$SCRIPT_DIR" \
    "$SCRIPT_DIR/cudnn_rnn_lstm_f32_oracle.c" \
    "$SCRIPT_DIR/cudnn_rnn_lstm_f32_oracle_test.c" -lm \
    -o "$TEMP_DIR/cudnn_rnn_lstm_f32_oracle_test"
"$TEMP_DIR/cudnn_rnn_lstm_f32_oracle_test"

python3 "$CUDA_DIR/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_rnn_lstm_init_f32_v1 --parameter-size 80 \
    --ptx "$CUDA_DIR/kernels/cudnn/rnn_lstm_f32.ptx" \
    --cubin "$CUDA_DIR/kernels/cudnn/rnn_lstm_f32.sm_86.cubin"
python3 "$CUDA_DIR/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_rnn_lstm_step_f32_v2 --parameter-size 128 \
    --ptx "$CUDA_DIR/kernels/cudnn/rnn_lstm_f32.ptx" \
    --cubin "$CUDA_DIR/kernels/cudnn/rnn_lstm_f32.sm_86.cubin"
python3 "$CUDA_DIR/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_rnn_lstm_init_reserve_f32_v1 --parameter-size 72 \
    --ptx "$CUDA_DIR/kernels/cudnn/rnn_lstm_f32.ptx" \
    --cubin "$CUDA_DIR/kernels/cudnn/rnn_lstm_f32.sm_86.cubin"

echo "RNN LSTM FP32 official ABI, host source, CPU oracle, PTX and cubin fixtures passed"
