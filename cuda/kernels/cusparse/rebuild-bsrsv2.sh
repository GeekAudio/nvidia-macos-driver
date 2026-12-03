#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
OUTPUT_DIR=${1:-$SCRIPT_DIR}
LLVM_BIN=${CUDA_LLVM_TOOLCHAIN_BIN:-"${HOME}/Library/Application Support/GeekAudio/CUDA-LLVM-Toolchain/prefix/bin"}
CLANG=${CLANG:-"$LLVM_BIN/clang"}
LLC=${LLC:-"$LLVM_BIN/llc"}
: "${PTXJIT:?set PTXJIT to the SDK ptxjit executable}"
: "${NVJITLINK:?set NVJITLINK to NVIDIA libnvJitLink.so.12}"
WORK=$(mktemp -d "${TMPDIR:-/tmp}/nvk-bsrsv2.XXXXXXXX")
trap 'rm -rf "$WORK"' EXIT HUP INT TERM

"$CLANG" --cuda-device-only --cuda-gpu-arch=sm_86 -nocudainc -nocudalib \
    '-D__global__=__attribute__((global))' \
    '-D__device__=__attribute__((device))' \
    -include __clang_cuda_builtin_vars.h -I "$SCRIPT_DIR" -O2 \
    -S -emit-llvm "$SCRIPT_DIR/bsrsv2.cu" -o "$WORK/device.ll"
"$LLC" -march=nvptx64 -mcpu=sm_86 -mattr=+ptx71 -O=2 \
    "$WORK/device.ll" -o "$WORK/bsrsv2.ptx"
if grep -Eq '\.local|%SP|^\s*\.extern' "$WORK/bsrsv2.ptx"; then
    echo 'BSRsv2 PTX uses unsupported local storage or external symbols' >&2
    exit 1
fi
"$PTXJIT" "$NVJITLINK" "$WORK/bsrsv2.ptx" "$WORK/bsrsv2.cubin"
for entry in nvk_cusparse_bsrsv2_analysis \
    nvk_cusparse_bsrsv2_solve_f32 nvk_cusparse_bsrsv2_solve_f64; do
    python3 "$SCRIPT_DIR/../cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 112 \
        --ptx "$WORK/bsrsv2.ptx" --cubin "$WORK/bsrsv2.cubin"
done
mkdir -p "$OUTPUT_DIR"
cp "$WORK/bsrsv2.ptx" "$OUTPUT_DIR/bsrsv2.ptx"
cp "$WORK/bsrsv2.cubin" "$OUTPUT_DIR/bsrsv2.sm_86.cubin"
shasum -a 256 "$OUTPUT_DIR/bsrsv2.ptx" "$OUTPUT_DIR/bsrsv2.sm_86.cubin"
