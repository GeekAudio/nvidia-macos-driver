#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
REPO_ROOT=$(CDPATH='' cd -- "$SCRIPT_DIR/../../.." && pwd -P)
TOOLCHAIN="$HOME/Library/Application Support/GeekAudio/CUDA-LLVM-Toolchain/prefix/bin"
CLANG=${CLANG:-"$TOOLCHAIN/clang"}
LLC=${LLC:-"$TOOLCHAIN/llc"}
PTXJIT=${PTXJIT:-"$REPO_ROOT/cuda/build/ptxjit"}
NVJITLINK=${NVJITLINK:-"$REPO_ROOT/cuda/build/nvvm-probe/libnvJitLink.so.12"}
PTX_OUTPUT=${PTX_OUTPUT:-"$SCRIPT_DIR/cholesky.ptx"}
CUBIN_OUTPUT=${CUBIN_OUTPUT:-"$SCRIPT_DIR/cholesky.sm_86.cubin"}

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

TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cusolver-cholesky.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM
mkdir -p "$(dirname -- "$PTX_OUTPUT")" "$(dirname -- "$CUBIN_OUTPUT")"

"$CLANG" --cuda-device-only --cuda-gpu-arch=sm_86 -nocudainc -nocudalib \
    '-D__global__=__attribute__((global))' \
    '-D__shared__=__attribute__((shared))' \
    -include __clang_cuda_builtin_vars.h -I "$SCRIPT_DIR" \
    -O2 -ffp-contract=off -S -emit-llvm \
    "$SCRIPT_DIR/cholesky.cu" -o "$TEMP_DIR/device.ll"
"$LLC" -march=nvptx64 -mcpu=sm_86 -mattr=+ptx80 -O=2 \
    "$TEMP_DIR/device.ll" -o "$TEMP_DIR/cholesky.ptx"

if grep -Eq '^([[:space:]]*\.extern|[[:space:]]*\.callprototype|[[:space:]]*call([[:space:].]|$))' \
    "$TEMP_DIR/cholesky.ptx"; then
    echo "Cholesky PTX unexpectedly has external symbols or function calls" >&2
    exit 1
fi
if grep -Eq '\.local|%SP' "$TEMP_DIR/cholesky.ptx"; then
    echo "Cholesky PTX unexpectedly uses thread-local storage" >&2
    exit 1
fi

"$PTXJIT" "$NVJITLINK" "$TEMP_DIR/cholesky.ptx" "$TEMP_DIR/cholesky.sm_86.cubin"
for entry in nvk_cusolver_spotrf nvk_cusolver_dpotrf; do
    python3 "$SCRIPT_DIR/../cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 32 \
        --ptx "$TEMP_DIR/cholesky.ptx" --cubin "$TEMP_DIR/cholesky.sm_86.cubin"
done
for entry in nvk_cusolver_spotrf_batched nvk_cusolver_dpotrf_batched; do
    python3 "$SCRIPT_DIR/../cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 32 \
        --ptx "$TEMP_DIR/cholesky.ptx" --cubin "$TEMP_DIR/cholesky.sm_86.cubin"
done
for entry in nvk_cusolver_spotrs nvk_cusolver_dpotrs; do
    python3 "$SCRIPT_DIR/../cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 48 \
        --ptx "$TEMP_DIR/cholesky.ptx" --cubin "$TEMP_DIR/cholesky.sm_86.cubin"
done
for entry in nvk_cusolver_spotrs_batched nvk_cusolver_dpotrs_batched; do
    python3 "$SCRIPT_DIR/../cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 48 \
        --ptx "$TEMP_DIR/cholesky.ptx" --cubin "$TEMP_DIR/cholesky.sm_86.cubin"
done

cp "$TEMP_DIR/cholesky.ptx" "$PTX_OUTPUT"
cp "$TEMP_DIR/cholesky.sm_86.cubin" "$CUBIN_OUTPUT"
shasum -a 256 "$PTX_OUTPUT" "$CUBIN_OUTPUT"
