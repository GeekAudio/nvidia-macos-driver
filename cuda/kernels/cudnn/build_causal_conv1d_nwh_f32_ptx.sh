#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
LLVM_BIN=${CUDA_LLVM_TOOLCHAIN_BIN:-"${HOME}/Library/Application Support/GeekAudio/CUDA-LLVM-Toolchain/prefix/bin"}
CLANG=${CLANG:-"$LLVM_BIN/clang"}
LLC=${LLC:-"$LLVM_BIN/llc"}
SOURCE=${1:-"$SCRIPT_DIR/causal_conv1d_nwh_f32.cu"}
OUTPUT=${2:-"$SCRIPT_DIR/causal_conv1d_nwh_f32.ptx"}
TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cudnn-causal-nwh-ptx.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM
mkdir -p "$(dirname "$OUTPUT")"

"$CLANG" --cuda-device-only --cuda-gpu-arch=sm_86 -nocudainc -nocudalib \
    '-D__global__=__attribute__((global))' \
    -include __clang_cuda_builtin_vars.h -I "$SCRIPT_DIR" -O2 \
    -S -emit-llvm "$SOURCE" -o "$TEMP_DIR/device.ll"
"$LLC" -march=nvptx64 -mcpu=sm_86 -mattr=+ptx71 -O=2 \
    "$TEMP_DIR/device.ll" -o "$OUTPUT"
grep -Fqx '.target sm_86' "$OUTPUT"
for ENTRY in \
    nvk_cudnn_causal_conv1d_nwh_forward_f32_v1 \
    nvk_cudnn_causal_conv1d_nwh_backward_dx_f32_v1 \
    nvk_cudnn_causal_conv1d_nwh_backward_dweight_f32_v1 \
    nvk_cudnn_causal_conv1d_nwh_backward_dbias_f32_v1; do
    grep -Eq "^[[:space:]]*\\.visible[[:space:]]+\\.entry[[:space:]]+$ENTRY([[:space:](])" "$OUTPUT"
done
grep -Eq '\.param[[:space:]]+\.align[[:space:]]+8[[:space:]]+\.b8[[:space:]]+[[:alnum:]_]+\[88\]' "$OUTPUT"
if grep -Eq '^[[:space:]]*\.local([[:space:]]|$)|\b(ld|st|cvta)\.local\b' "$OUTPUT"; then
    echo "PTX contains local-memory/stack storage" >&2
    exit 1
fi
shasum -a 256 "$OUTPUT"
