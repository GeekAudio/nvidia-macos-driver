#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
REPO_ROOT=$(CDPATH='' cd -- "$SCRIPT_DIR/../../.." && pwd -P)
TOOLCHAIN_BIN=${CUDA_LLVM_TOOLCHAIN_BIN:-"${HOME}/Library/Application Support/GeekAudio/CUDA-LLVM-Toolchain/prefix/bin"}
CLANG=${CLANG:-"$TOOLCHAIN_BIN/clang"}
LLC=${LLC:-"$TOOLCHAIN_BIN/llc"}
PTXJIT=${PTXJIT:-"$REPO_ROOT/cuda/build/ptxjit"}
NVJITLINK=${NVJITLINK:-"$REPO_ROOT/cuda/build/nvvm-probe/libnvJitLink.so.12"}
PYTHON=${PYTHON:-python3}
OUTPUT_DIR=${1:-"$SCRIPT_DIR"}
TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cublas-reductions-complex.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM

for executable in "$CLANG" "$LLC" "$PTXJIT"; do
    if [ ! -x "$executable" ]; then
        echo "missing executable: $executable" >&2
        exit 1
    fi
done
if [ ! -f "$NVJITLINK" ]; then
    echo "missing NVJITLINK library: $NVJITLINK" >&2
    exit 1
fi

"$CLANG" --cuda-device-only --cuda-gpu-arch=sm_86 -nocudainc -nocudalib \
    '-D__global__=__attribute__((global))' \
    '-D__device__=__attribute__((device))' \
    '-D__shared__=__attribute__((shared))' \
    '-D__forceinline__=inline' \
    -include __clang_cuda_builtin_vars.h -I "$SCRIPT_DIR" \
    -O2 -ffp-contract=off -S -emit-llvm "$SCRIPT_DIR/reductions_complex.cu" \
    -o "$TEMP_DIR/device.ll"
"$LLC" -march=nvptx64 -mcpu=sm_86 -mattr=+ptx71 -O=2 \
    "$TEMP_DIR/device.ll" -o "$TEMP_DIR/reductions_complex.ptx"
grep -Fqx '.version 7.1' "$TEMP_DIR/reductions_complex.ptx"
grep -Fqx '.target sm_86' "$TEMP_DIR/reductions_complex.ptx"
if grep -Eq '^[[:space:]]*\.local|%SP' "$TEMP_DIR/reductions_complex.ptx"; then
    echo "complex reductions PTX unexpectedly uses thread-local storage" >&2
    exit 1
fi
if grep -Eq '^[[:space:]]*call([[:space:].]|$)|^[[:space:]]*\.extern|^[[:space:]]*\.callprototype' \
    "$TEMP_DIR/reductions_complex.ptx"; then
    echo "complex reductions PTX contains calls or unresolved external symbols" >&2
    exit 1
fi
"$PTXJIT" "$NVJITLINK" "$TEMP_DIR/reductions_complex.ptx" \
    "$TEMP_DIR/reductions_complex.sm_86.cubin"
for entry in nvk_cublas_reduce_c32_partial nvk_cublas_reduce_c64_partial; do
    "$PYTHON" "$SCRIPT_DIR/../cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 48 \
        --ptx "$TEMP_DIR/reductions_complex.ptx" \
        --cubin "$TEMP_DIR/reductions_complex.sm_86.cubin"
done
for entry in nvk_cublas_reduce_c32_final nvk_cublas_reduce_c64_final; do
    "$PYTHON" "$SCRIPT_DIR/../cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 32 \
        --ptx "$TEMP_DIR/reductions_complex.ptx" \
        --cubin "$TEMP_DIR/reductions_complex.sm_86.cubin"
done
mkdir -p "$OUTPUT_DIR"
cp "$TEMP_DIR/reductions_complex.ptx" "$TEMP_DIR/reductions_complex.sm_86.cubin" "$OUTPUT_DIR/"
shasum -a 256 "$OUTPUT_DIR/reductions_complex.ptx" "$OUTPUT_DIR/reductions_complex.sm_86.cubin"
