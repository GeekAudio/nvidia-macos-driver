#!/bin/sh
set -eu
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
REPO_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/../../.." && pwd -P)
CLANG=${CLANG:-clang}
LLC=${LLC:-llc}
PTXJIT=${PTXJIT:-"$REPO_ROOT/cuda/build/ptxjit"}
NVJITLINK=${NVJITLINK:-"$REPO_ROOT/cuda/build/nvvm-probe/libnvJitLink.so.12"}
PTX_OUTPUT=${PTX_OUTPUT:-"$SCRIPT_DIR/lu_batched.ptx"}
CUBIN_OUTPUT=${CUBIN_OUTPUT:-"$SCRIPT_DIR/lu_batched.sm_86.cubin"}
TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cublas-lu-batched.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM
mkdir -p "$(dirname -- "$PTX_OUTPUT")" "$(dirname -- "$CUBIN_OUTPUT")"
"$CLANG" --cuda-device-only --cuda-gpu-arch=sm_86 -nocudainc -nocudalib \
    '-D__global__=__attribute__((global))' '-D__shared__=__attribute__((shared))' \
    -include __clang_cuda_builtin_vars.h -I "$SCRIPT_DIR" \
    -O2 -ffp-contract=off -S -emit-llvm "$SCRIPT_DIR/lu_batched.cu" \
    -o "$TEMP_DIR/device.ll"
"$LLC" -march=nvptx64 -mcpu=sm_86 -mattr=+ptx80 -O=2 \
    "$TEMP_DIR/device.ll" -o "$TEMP_DIR/lu_batched.ptx"
if grep -Eq '^([[:space:]]*\.extern|[[:space:]]*\.callprototype|[[:space:]]*call([[:space:].]|$))' \
    "$TEMP_DIR/lu_batched.ptx"; then
    echo "batched LU PTX unexpectedly has external symbols or function calls" >&2
    exit 1
fi
if grep -Eq '(^|[[:space:]])\.local([[:space:].]|$)|%SP([[:space:],;]|$)' \
    "$TEMP_DIR/lu_batched.ptx"; then
    echo "batched LU PTX unexpectedly uses a local stack or stack pointer" >&2
    exit 1
fi
"$PTXJIT" "$NVJITLINK" "$TEMP_DIR/lu_batched.ptx" "$TEMP_DIR/lu_batched.sm_86.cubin"
for entry in nvk_cublas_sgetrf_batched nvk_cublas_dgetrf_batched \
             nvk_cublas_cgetrf_batched nvk_cublas_zgetrf_batched \
             nvk_cublas_sgetrs_batched nvk_cublas_dgetrs_batched \
             nvk_cublas_cgetrs_batched nvk_cublas_zgetrs_batched; do
    python3 "$SCRIPT_DIR/../cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 56 \
        --ptx "$TEMP_DIR/lu_batched.ptx" --cubin "$TEMP_DIR/lu_batched.sm_86.cubin"
done
cp "$TEMP_DIR/lu_batched.ptx" "$PTX_OUTPUT"
cp "$TEMP_DIR/lu_batched.sm_86.cubin" "$CUBIN_OUTPUT"
shasum -a 256 "$PTX_OUTPUT" "$CUBIN_OUTPUT"
