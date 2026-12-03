#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
REPO_ROOT=$(CDPATH='' cd -- "$SCRIPT_DIR/../../.." && pwd -P)
TOOLCHAIN="$HOME/Library/Application Support/GeekAudio/CUDA-LLVM-Toolchain/prefix/bin"
CLANG=${CLANG:-"$TOOLCHAIN/clang"}
LLC=${LLC:-"$TOOLCHAIN/llc"}
PTXJIT=${PTXJIT:-"$REPO_ROOT/cuda/build/ptxjit"}
NVJITLINK=${NVJITLINK:-"$REPO_ROOT/cuda/build/nvvm-probe/libnvJitLink.so.12"}
PTX_OUTPUT=${PTX_OUTPUT:-"$SCRIPT_DIR/complex_cholesky.ptx"}
CUBIN_OUTPUT=${CUBIN_OUTPUT:-"$SCRIPT_DIR/complex_cholesky.sm_86.cubin"}

for tool in "$CLANG" "$LLC" "$PTXJIT"; do
    if [ ! -x "$tool" ]; then
        echo "missing executable: $tool" >&2
        exit 1
    fi
done
if [ ! -f "$NVJITLINK" ]; then
    echo "missing nvJitLink library: $NVJITLINK" >&2
    exit 1
fi

TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cusolver-complex.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM
mkdir -p "$(dirname -- "$PTX_OUTPUT")" "$(dirname -- "$CUBIN_OUTPUT")"

"$CLANG" --cuda-device-only --cuda-gpu-arch=sm_86 -nocudainc -nocudalib \
    '-D__global__=__attribute__((global))' \
    '-D__shared__=__attribute__((shared))' \
    -include __clang_cuda_builtin_vars.h -I "$SCRIPT_DIR" \
    -O2 -ffp-contract=off -S -emit-llvm \
    "$SCRIPT_DIR/complex_cholesky.cu" -o "$TEMP_DIR/device.ll"
"$LLC" -march=nvptx64 -mcpu=sm_86 -mattr=+ptx80 -O=2 \
    "$TEMP_DIR/device.ll" -o "$TEMP_DIR/complex_cholesky.ptx"

if grep -Eq '^([[:space:]]*\.extern|[[:space:]]*\.callprototype|[[:space:]]*call([[:space:].]|$))' \
    "$TEMP_DIR/complex_cholesky.ptx"; then
    echo "complex Cholesky PTX unexpectedly has external symbols or function calls" >&2
    exit 1
fi
if grep -Eq '\.local|%SP' "$TEMP_DIR/complex_cholesky.ptx"; then
    echo "complex Cholesky PTX unexpectedly uses thread-local storage" >&2
    exit 1
fi

"$PTXJIT" "$NVJITLINK" "$TEMP_DIR/complex_cholesky.ptx" \
    "$TEMP_DIR/complex_cholesky.sm_86.cubin"
for entry in nvk_cusolver_cpotrf nvk_cusolver_zpotrf \
             nvk_cusolver_cpotrf_batched nvk_cusolver_zpotrf_batched; do
    python3 "$SCRIPT_DIR/../cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 32 \
        --ptx "$TEMP_DIR/complex_cholesky.ptx" \
        --cubin "$TEMP_DIR/complex_cholesky.sm_86.cubin"
done
for entry in nvk_cusolver_cpotrs nvk_cusolver_zpotrs \
             nvk_cusolver_cpotrs_batched nvk_cusolver_zpotrs_batched; do
    python3 "$SCRIPT_DIR/../cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 48 \
        --ptx "$TEMP_DIR/complex_cholesky.ptx" \
        --cubin "$TEMP_DIR/complex_cholesky.sm_86.cubin"
done
cp "$TEMP_DIR/complex_cholesky.ptx" "$PTX_OUTPUT"
cp "$TEMP_DIR/complex_cholesky.sm_86.cubin" "$CUBIN_OUTPUT"
shasum -a 256 "$PTX_OUTPUT" "$CUBIN_OUTPUT"
