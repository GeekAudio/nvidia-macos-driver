#!/bin/sh
set -eu

if [ "$#" -gt 2 ]; then
    echo "usage: $0 [source.cu [output.ptx]]" >&2
    exit 2
fi

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
CUDA_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd -P)
LLVM_BIN=${CUDA_LLVM_TOOLCHAIN_BIN:-"/Users/geek/Library/Application Support/GeekAudio/CUDA-LLVM-Toolchain/prefix/bin"}
CLANG=${CLANG:-"$LLVM_BIN/clang"}
LLC=${LLC:-"$LLVM_BIN/llc"}
SOURCE=${1:-"$SCRIPT_DIR/rnn_lstm_backward_f32.cu"}
OUTPUT=${2:-"$SCRIPT_DIR/rnn_lstm_backward_f32.ptx"}
TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cudnn-rnn-bwd-ptx.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM
mkdir -p "$(dirname "$OUTPUT")"

"$CLANG" --cuda-device-only --cuda-gpu-arch=sm_86 -nocudainc -nocudalib \
    '-D__global__=__attribute__((global))' \
    '-D__device__=__attribute__((device))' \
    '-D__shared__=__attribute__((shared))' \
    '-D__forceinline__=inline' \
    -include __clang_cuda_builtin_vars.h -I "$SCRIPT_DIR" -O2 \
    -S -emit-llvm "$SOURCE" -o "$TEMP_DIR/device.ll"
"$LLC" -march=nvptx64 -mcpu=sm_86 -mattr=+ptx71 -O=2 \
    "$TEMP_DIR/device.ll" -o "$OUTPUT"
grep -Fqx '.target sm_86' "$OUTPUT"
if grep -Eq '\.local([[:space:]]|\.)|%SP' "$OUTPUT"; then
    echo "RNN LSTM backward PTX must not use local-memory stack or %SP" >&2
    exit 1
fi

python3 "$CUDA_DIR/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_rnn_lstm_backward_init_f32_v1 --parameter-size 56 --ptx "$OUTPUT"
python3 "$CUDA_DIR/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_rnn_lstm_backward_gate_f32_v1 --parameter-size 88 --ptx "$OUTPUT"
python3 "$CUDA_DIR/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_rnn_lstm_backward_recurrent_f32_v1 --parameter-size 64 --ptx "$OUTPUT"
python3 "$CUDA_DIR/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_rnn_lstm_backward_input_f32_v1 --parameter-size 56 --ptx "$OUTPUT"
python3 "$CUDA_DIR/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_rnn_lstm_backward_finish_f32_v1 --parameter-size 72 --ptx "$OUTPUT"
python3 "$CUDA_DIR/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_rnn_lstm_backward_wgrad_f32_v1 --parameter-size 88 --ptx "$OUTPUT"
shasum -a 256 "$OUTPUT"
