#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
OUTPUT_DIR=${1:-$SCRIPT_DIR}
LLVM_BIN=${CUDA_LLVM_TOOLCHAIN_BIN:-"${HOME}/Library/Application Support/GeekAudio/CUDA-LLVM-Toolchain/prefix/bin"}
CLANG=${CLANG:-"$LLVM_BIN/clang"}
LLC=${LLC:-"$LLVM_BIN/llc"}
: "${PTXJIT:?set PTXJIT to the SDK ptxjit executable}"
: "${NVJITLINK:?set NVJITLINK to NVIDIA libnvJitLink.so.12}"
WORK=$(mktemp -d "${TMPDIR:-/tmp}/nvk-bsrsm2.XXXXXXXX")
trap 'rm -rf "$WORK"' EXIT HUP INT TERM

"$CLANG" --cuda-device-only --cuda-gpu-arch=sm_86 -nocudainc -nocudalib \
    '-D__global__=__attribute__((global))' \
    '-D__device__=__attribute__((device))' \
    -include __clang_cuda_builtin_vars.h -I "$SCRIPT_DIR" -O2 \
    -S -emit-llvm "$SCRIPT_DIR/bsrsm2.cu" -o "$WORK/device.ll"
"$LLC" -march=nvptx64 -mcpu=sm_86 -mattr=+ptx71 -O=2 \
    "$WORK/device.ll" -o "$WORK/bsrsm2.ptx"
if ! grep -Fqx '.target sm_86' "$WORK/bsrsm2.ptx"; then
    echo 'BSRSM2 PTX does not target sm_86' >&2
    exit 1
fi
if grep -Eq '\.local|%SP|^[[:space:]]*\.extern' "$WORK/bsrsm2.ptx"; then
    echo 'BSRSM2 PTX uses unsupported local storage or external symbols' >&2
    exit 1
fi
"$PTXJIT" "$NVJITLINK" "$WORK/bsrsm2.ptx" "$WORK/bsrsm2.cubin"
for entry in nvk_cusparse_bsrsm2_analysis \
    nvk_cusparse_bsrsm2_solve_f32 nvk_cusparse_bsrsm2_solve_f64 \
    nvk_cusparse_bsrsm2_solve_c32 nvk_cusparse_bsrsm2_solve_c64; do
    python3 "$SCRIPT_DIR/../cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 136 \
        --ptx "$WORK/bsrsm2.ptx" --cubin "$WORK/bsrsm2.cubin"
done
mkdir -p "$OUTPUT_DIR"
cp "$WORK/bsrsm2.ptx" "$OUTPUT_DIR/bsrsm2.ptx"
cp "$WORK/bsrsm2.cubin" "$OUTPUT_DIR/bsrsm2.sm_86.cubin"
shasum -a 256 "$OUTPUT_DIR/bsrsm2.ptx" "$OUTPUT_DIR/bsrsm2.sm_86.cubin"
