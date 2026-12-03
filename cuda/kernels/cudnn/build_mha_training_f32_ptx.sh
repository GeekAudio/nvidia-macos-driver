#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
LLVM_BIN=${CUDA_LLVM_TOOLCHAIN_BIN:-"${HOME}/Library/Application Support/GeekAudio/CUDA-LLVM-Toolchain/prefix/bin"}
CLANG=${CLANG:-"$LLVM_BIN/clang"}
LLC=${LLC:-"$LLVM_BIN/llc"}
SOURCE=${1:-"$SCRIPT_DIR/mha_training_f32.cu"}
OUTPUT=${2:-"$SCRIPT_DIR/mha_training_f32.ptx"}
VERIFY="$SCRIPT_DIR/../cublaslt/verify_cubin.py"
TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cudnn-mha-training-ptx.XXXXXX")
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
for entry in \
    nvk_cudnn_mha_train_project_kv_v2 \
    nvk_cudnn_mha_train_forward_v2 \
    nvk_cudnn_mha_train_output_v2 \
    nvk_cudnn_mha_train_bwd_query_v2 \
    nvk_cudnn_mha_train_bwd_kv_v2 \
    nvk_cudnn_mha_train_bwd_reduce_q_v2 \
    nvk_cudnn_mha_train_bwd_reduce_k_v2 \
    nvk_cudnn_mha_train_bwd_reduce_v_v2 \
    nvk_cudnn_mha_train_bwd_weights_v2; do
    python3 "$VERIFY" --entry "$entry" --parameter-size 320 --ptx "$OUTPUT"
done
shasum -a 256 "$OUTPUT"
