#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
LLVM_BIN=${CUDA_LLVM_TOOLCHAIN_BIN:-"${HOME}/Library/Application Support/GeekAudio/CUDA-LLVM-Toolchain/prefix/bin"}
CLANG=${CLANG:-"$LLVM_BIN/clang"}
LLC=${LLC:-"$LLVM_BIN/llc"}
SOURCE=${1:-"$SCRIPT_DIR/rnn_tanh_f32.cu"}
OUTPUT=${2:-"$SCRIPT_DIR/rnn_tanh_f32.ptx"}
TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cudnn-rnn-tanh-ptx.XXXXXX")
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
python3 "$SCRIPT_DIR/../cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_rnn_tanh_init_f32_v1 --parameter-size 48 --ptx "$OUTPUT"
python3 "$SCRIPT_DIR/../cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_rnn_tanh_step_f32_v1 --parameter-size 80 --ptx "$OUTPUT"
python3 "$SCRIPT_DIR/../cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_rnn_tanh_training_init_f32_v1 --parameter-size 56 --ptx "$OUTPUT"
python3 "$SCRIPT_DIR/../cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_rnn_tanh_training_lengths_f32_v1 --parameter-size 32 --ptx "$OUTPUT"
python3 "$SCRIPT_DIR/../cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_rnn_tanh_training_lengths_full_f32_v1 --parameter-size 32 --ptx "$OUTPUT"
python3 "$SCRIPT_DIR/../cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_rnn_tanh_training_step_f32_v1 --parameter-size 88 --ptx "$OUTPUT"
python3 "$SCRIPT_DIR/../cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_rnn_tanh_backward_delta_f32_v1 --parameter-size 80 --ptx "$OUTPUT"
python3 "$SCRIPT_DIR/../cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_rnn_tanh_backward_dx_f32_v1 --parameter-size 48 --ptx "$OUTPUT"
python3 "$SCRIPT_DIR/../cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_rnn_tanh_backward_dhx_f32_v1 --parameter-size 64 --ptx "$OUTPUT"
python3 "$SCRIPT_DIR/../cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_rnn_tanh_backward_weights_f32_v1 --parameter-size 64 --ptx "$OUTPUT"
if grep -Eq '(^|[[:space:]])\.local([[:space:]]|$)|%SP' "$OUTPUT"; then
    echo "RNN TANH PTX unexpectedly uses local stack storage" >&2
    exit 1
fi
python3 "$SCRIPT_DIR/verify_rnn_tanh_f32_cubin.py" --ptx "$OUTPUT"
shasum -a 256 "$OUTPUT"
