#!/bin/sh
set -eu
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
LLVM_BIN=${CUDA_LLVM_TOOLCHAIN_BIN:-"${HOME}/Library/Application Support/GeekAudio/CUDA-LLVM-Toolchain/prefix/bin"}
CLANG=${CLANG:-"$LLVM_BIN/clang"}
LLC=${LLC:-"$LLVM_BIN/llc"}
SOURCE=${1:-"$SCRIPT_DIR/fft_causal_conv1d_backward_f32.cu"}
OUTPUT=${2:-"$SCRIPT_DIR/fft_causal_conv1d_backward_f32.ptx"}
TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-fft-causal-bwd-ptx.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM
mkdir -p "$(dirname "$OUTPUT")"
"$CLANG" --cuda-device-only --cuda-gpu-arch=sm_86 -nocudainc -nocudalib \
    '-D__global__=__attribute__((global))' \
    -include __clang_cuda_builtin_vars.h -I "$SCRIPT_DIR" -O2 \
    -S -emit-llvm "$SOURCE" -o "$TEMP_DIR/device.ll"
"$LLC" -march=nvptx64 -mcpu=sm_86 -mattr=+ptx71 -O=2 \
    "$TEMP_DIR/device.ll" -o "$OUTPUT"
python3 "$SCRIPT_DIR/verify_fft_causal_conv1d_backward_f32_cubin.py" \
    --ptx "$OUTPUT"
shasum -a 256 "$OUTPUT"
