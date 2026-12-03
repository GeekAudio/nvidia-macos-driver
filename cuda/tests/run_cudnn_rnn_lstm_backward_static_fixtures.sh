#!/bin/sh
set -eu

if [ "$#" -gt 3 ]; then
    echo "usage: $0 [official-cudnn-include [cuda-runtime-include [cuda-crt-include]]]" >&2
    exit 2
fi

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
CUDA_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd -P)
OFFICIAL_CUDNN_INCLUDE=${1:-"$CUDA_DIR/build/official-headers/cudnn/include"}
CUDA_RUNTIME_INCLUDE=${2:-"$CUDA_DIR/build/official-headers/nvidia-cuda-runtime-cu12-12.9.79/nvidia/cuda_runtime/include"}
CUDA_CRT_INCLUDE=${3:-"$CUDA_DIR/build/official-headers/nvidia-cuda-nvcc-cu12-12.9.86/nvidia/cuda_nvcc/include"}
CC=${CC:-clang}
TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cudnn-rnn-bwd-fixtures.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM

"$CC" -std=c11 -fsyntax-only -Wall -Wextra -Werror \
    -DNVK_RNN_ABI_REQUIRE_OFFICIAL_VERSION=1 \
    -DNVK_RNN_ABI_INCLUDE_OFFICIAL_ADV=1 \
    -I "$OFFICIAL_CUDNN_INCLUDE" -I "$CUDA_RUNTIME_INCLUDE" \
    -I "$CUDA_CRT_INCLUDE" "$SCRIPT_DIR/cudnn_rnn_lstm_backward_f32_official_abi.c"
"$CC" -std=c11 -fsyntax-only -Wall -Wextra -Werror \
    -I "$CUDA_DIR/include" "$SCRIPT_DIR/cudnn_rnn_lstm_backward_f32_official_abi.c"
"$CC" -std=c11 -fsyntax-only -Wall -Wextra -Werror \
    -I "$CUDA_DIR/include" -I "$CUDA_DIR" \
    "$CUDA_DIR/cudnn_rnn_backward_execute.c"
"$CC" -std=c11 -fsyntax-only -Wall -Wextra -Werror \
    -I "$CUDA_DIR/kernels/cudnn" -I "$SCRIPT_DIR" \
    "$SCRIPT_DIR/cudnn_rnn_lstm_backward_f32_oracle.c"
"$CC" -std=c11 -O2 -Wall -Wextra -Werror -I "$SCRIPT_DIR" \
    -I "$CUDA_DIR/kernels/cudnn" \
    "$SCRIPT_DIR/cudnn_rnn_lstm_backward_f32_oracle.c" \
    "$SCRIPT_DIR/cudnn_rnn_lstm_backward_f32_oracle_test.c" -lm \
    -o "$TEMP_DIR/cudnn_rnn_lstm_backward_f32_oracle_test"
"$TEMP_DIR/cudnn_rnn_lstm_backward_f32_oracle_test"

sh "$CUDA_DIR/kernels/cudnn/build_rnn_lstm_backward_f32_ptx.sh" \
    "$CUDA_DIR/kernels/cudnn/rnn_lstm_backward_f32.cu" \
    "$CUDA_DIR/kernels/cudnn/rnn_lstm_backward_f32.ptx"

RNN_BWD_PTXJIT=${PTXJIT:-"$CUDA_DIR/build/ptxjit"}
RNN_BWD_NVJITLINK=${NVJITLINK:-"$CUDA_DIR/build/nvvm-probe/libnvJitLink.so.12"}
if [ -x "$RNN_BWD_PTXJIT" ] && [ -f "$RNN_BWD_NVJITLINK" ]; then
    sh "$CUDA_DIR/kernels/cudnn/build_rnn_lstm_backward_f32_cubin.sh" \
        "$RNN_BWD_PTXJIT" "$RNN_BWD_NVJITLINK"
elif [ -f "$CUDA_DIR/kernels/cudnn/rnn_lstm_backward_f32.sm_86.cubin" ]; then
    python3 "$CUDA_DIR/kernels/cublaslt/verify_cubin.py" \
        --entry nvk_cudnn_rnn_lstm_backward_init_f32_v1 --parameter-size 56 \
        --ptx "$CUDA_DIR/kernels/cudnn/rnn_lstm_backward_f32.ptx" \
        --cubin "$CUDA_DIR/kernels/cudnn/rnn_lstm_backward_f32.sm_86.cubin"
    python3 "$CUDA_DIR/kernels/cublaslt/verify_cubin.py" \
        --entry nvk_cudnn_rnn_lstm_backward_gate_f32_v1 --parameter-size 88 \
        --ptx "$CUDA_DIR/kernels/cudnn/rnn_lstm_backward_f32.ptx" \
        --cubin "$CUDA_DIR/kernels/cudnn/rnn_lstm_backward_f32.sm_86.cubin"
    python3 "$CUDA_DIR/kernels/cublaslt/verify_cubin.py" \
        --entry nvk_cudnn_rnn_lstm_backward_recurrent_f32_v1 --parameter-size 64 \
        --ptx "$CUDA_DIR/kernels/cudnn/rnn_lstm_backward_f32.ptx" \
        --cubin "$CUDA_DIR/kernels/cudnn/rnn_lstm_backward_f32.sm_86.cubin"
    python3 "$CUDA_DIR/kernels/cublaslt/verify_cubin.py" \
        --entry nvk_cudnn_rnn_lstm_backward_input_f32_v1 --parameter-size 56 \
        --ptx "$CUDA_DIR/kernels/cudnn/rnn_lstm_backward_f32.ptx" \
        --cubin "$CUDA_DIR/kernels/cudnn/rnn_lstm_backward_f32.sm_86.cubin"
    python3 "$CUDA_DIR/kernels/cublaslt/verify_cubin.py" \
        --entry nvk_cudnn_rnn_lstm_backward_finish_f32_v1 --parameter-size 72 \
        --ptx "$CUDA_DIR/kernels/cudnn/rnn_lstm_backward_f32.ptx" \
        --cubin "$CUDA_DIR/kernels/cudnn/rnn_lstm_backward_f32.sm_86.cubin"
    python3 "$CUDA_DIR/kernels/cublaslt/verify_cubin.py" \
        --entry nvk_cudnn_rnn_lstm_backward_wgrad_f32_v1 --parameter-size 88 \
        --ptx "$CUDA_DIR/kernels/cudnn/rnn_lstm_backward_f32.ptx" \
        --cubin "$CUDA_DIR/kernels/cudnn/rnn_lstm_backward_f32.sm_86.cubin"
else
    echo "CUBIN fixture skipped: set PTXJIT and NVJITLINK or provide a cubin" >&2
fi

echo "cuDNN RNN LSTM backward ABI, CPU gradients, PTX/CUBIN ABI and no-stack fixtures passed"
