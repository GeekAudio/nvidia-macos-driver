#!/bin/sh
set -eu
SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
REPO_ROOT=$(CDPATH='' cd -- "$SCRIPT_DIR/../../.." && pwd -P)
TOOLCHAIN="$HOME/Library/Application Support/GeekAudio/CUDA-LLVM-Toolchain/prefix/bin"
CLANG=${CLANG:-"$TOOLCHAIN/clang"}
LLC=${LLC:-"$TOOLCHAIN/llc"}
PTXJIT=${PTXJIT:-"$REPO_ROOT/cuda/build/ptxjit"}
NVJITLINK=${NVJITLINK:-"$HOME/Library/Caches/GeekAudio/NVK-CUDA/nvJitLink-12.9.86/libnvJitLink.so.12"}
PTX_OUTPUT=${PTX_OUTPUT:-"$SCRIPT_DIR/gels_batched.ptx"}
CUBIN_OUTPUT=${CUBIN_OUTPUT:-"$SCRIPT_DIR/gels_batched.sm_86.cubin"}
TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cublas-gels-batched.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM
mkdir -p "$(dirname -- "$PTX_OUTPUT")" "$(dirname -- "$CUBIN_OUTPUT")"

"$CLANG" --cuda-device-only --cuda-gpu-arch=sm_86 -nocudainc -nocudalib \
    '-D__global__=__attribute__((global))' '-D__shared__=__attribute__((shared))' \
    -include __clang_cuda_builtin_vars.h -I "$SCRIPT_DIR" \
    -O2 -ffp-contract=off -S -emit-llvm \
    "$SCRIPT_DIR/gels_batched.cu" -o "$TEMP_DIR/gels_batched.ll"
"$LLC" -march=nvptx64 -mcpu=sm_86 -mattr=+ptx80 -O=2 \
    "$TEMP_DIR/gels_batched.ll" -o "$TEMP_DIR/gels_batched.ptx"

if grep -Eq '^([[:space:]]*\.extern|[[:space:]]*\.callprototype|[[:space:]]*call([[:space:].]|$))' \
    "$TEMP_DIR/gels_batched.ptx"; then
    echo "batched GELS PTX unexpectedly has external symbols or function calls" >&2
    exit 1
fi
if grep -Eq '\.local|%SP' "$TEMP_DIR/gels_batched.ptx"; then
    echo "batched GELS PTX unexpectedly uses thread-local storage" >&2
    exit 1
fi

"$PTXJIT" "$NVJITLINK" "$TEMP_DIR/gels_batched.ptx" \
    "$TEMP_DIR/gels_batched.sm_86.cubin"
for entry in nvk_cublas_sgels_batched nvk_cublas_dgels_batched \
             nvk_cublas_cgels_batched nvk_cublas_zgels_batched; do
    python3 "$SCRIPT_DIR/../cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 48 \
        --ptx "$TEMP_DIR/gels_batched.ptx" \
        --cubin "$TEMP_DIR/gels_batched.sm_86.cubin"
done
cp "$TEMP_DIR/gels_batched.ptx" "$PTX_OUTPUT"
cp "$TEMP_DIR/gels_batched.sm_86.cubin" "$CUBIN_OUTPUT"
shasum -a 256 "$PTX_OUTPUT" "$CUBIN_OUTPUT"
