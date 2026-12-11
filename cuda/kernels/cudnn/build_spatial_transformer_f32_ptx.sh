#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
LLVM_BIN=${CUDA_LLVM_TOOLCHAIN_BIN:-"${HOME}/Library/Application Support/GeekAudio/CUDA-LLVM-Toolchain/prefix/bin"}
CLANG=${CLANG:-"$LLVM_BIN/clang"}
LLC=${LLC:-"$LLVM_BIN/llc"}
SOURCE=${1:-"$SCRIPT_DIR/spatial_transformer_f32.cu"}
OUTPUT=${2:-"$SCRIPT_DIR/spatial_transformer_f32.ptx"}
TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cudnn-spatial-transformer-ptx.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM
mkdir -p "$(dirname "$OUTPUT")"

"$CLANG" --cuda-device-only --cuda-gpu-arch=sm_86 -nocudainc -nocudalib \
    '-D__global__=__attribute__((global))' \
    -include __clang_cuda_builtin_vars.h -I "$SCRIPT_DIR" -O2 \
    -S -emit-llvm "$SOURCE" -o "$TEMP_DIR/device.ll"
"$LLC" -march=nvptx64 -mcpu=sm_86 -mattr=+ptx71 -O=2 \
    "$TEMP_DIR/device.ll" -o "$OUTPUT"
grep -Fqx '.target sm_86' "$OUTPUT"
grep -Eq '^[[:space:]]*\.visible[[:space:]]+\.entry[[:space:]]+nvk_cudnn_st_grid_forward_f32_v1' "$OUTPUT"
grep -Eq '^[[:space:]]*\.visible[[:space:]]+\.entry[[:space:]]+nvk_cudnn_st_grid_backward_f32_v1' "$OUTPUT"
grep -Eq '^[[:space:]]*\.visible[[:space:]]+\.entry[[:space:]]+nvk_cudnn_st_sampler_forward_f32_v1' "$OUTPUT"
grep -Eq '^[[:space:]]*\.visible[[:space:]]+\.entry[[:space:]]+nvk_cudnn_st_sampler_forward_f16_v1' "$OUTPUT"
grep -Eq '^[[:space:]]*\.visible[[:space:]]+\.entry[[:space:]]+nvk_cudnn_st_sampler_forward_bf16_v1' "$OUTPUT"
grep -Eq '^[[:space:]]*\.visible[[:space:]]+\.entry[[:space:]]+nvk_cudnn_st_sampler_backward_init_f32_v1' "$OUTPUT"
grep -Eq '^[[:space:]]*\.visible[[:space:]]+\.entry[[:space:]]+nvk_cudnn_st_sampler_backward_f32_v1' "$OUTPUT"
grep -Eq '^[[:space:]]*\.visible[[:space:]]+\.entry[[:space:]]+nvk_cudnn_st_sampler_backward_f16_v1' "$OUTPUT"
grep -Eq '^[[:space:]]*\.visible[[:space:]]+\.entry[[:space:]]+nvk_cudnn_st_sampler_backward_bf16_v1' "$OUTPUT"
grep -Eq '^[[:space:]]*\.visible[[:space:]]+\.entry[[:space:]]+nvk_cudnn_st_sampler_backward_dx_f16_v1' "$OUTPUT"
grep -Eq '^[[:space:]]*\.visible[[:space:]]+\.entry[[:space:]]+nvk_cudnn_st_sampler_backward_dx_bf16_v1' "$OUTPUT"
grep -Eq '\.param[[:space:]]+\.align[[:space:]]+8[[:space:]]+\.b8[[:space:]]+[[:alnum:]_]+\[32\]' "$OUTPUT"
grep -Eq '\.param[[:space:]]+\.align[[:space:]]+8[[:space:]]+\.b8[[:space:]]+[[:alnum:]_]+\[80\]' "$OUTPUT"
grep -Eq '\.param[[:space:]]+\.align[[:space:]]+8[[:space:]]+\.b8[[:space:]]+[[:alnum:]_]+\[120\]' "$OUTPUT"
shasum -a 256 "$OUTPUT"
