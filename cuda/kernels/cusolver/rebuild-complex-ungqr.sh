#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
REPO_ROOT=$(CDPATH='' cd -- "$SCRIPT_DIR/../../.." && pwd -P)
TOOLCHAIN="${CUDA_LLVM_TOOLCHAIN:-$HOME/Library/Application Support/GeekAudio/CUDA-LLVM-Toolchain/prefix/bin}"
CLANG=${CLANG:-"$TOOLCHAIN/clang"}
LLC=${LLC:-"$TOOLCHAIN/llc"}
PTXJIT=${PTXJIT:-"$REPO_ROOT/cuda/build/ptxjit"}
NVJITLINK=${NVJITLINK:-"$REPO_ROOT/cuda/build/nvvm-probe/lib/libnvJitLink.so.12"}
PTX_OUTPUT=${PTX_OUTPUT:-"$SCRIPT_DIR/complex_ungqr.ptx"}
CUBIN_OUTPUT=${CUBIN_OUTPUT:-"$SCRIPT_DIR/complex_ungqr.sm_86.cubin"}

for tool in "$CLANG" "$LLC" "$PTXJIT"; do
    test -x "$tool" || { echo "missing executable: $tool" >&2; exit 1; }
done
test -f "$NVJITLINK" || { echo "missing nvJitLink library: $NVJITLINK" >&2; exit 1; }

TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cusolver-complex-ungqr.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM
mkdir -p "$(dirname -- "$PTX_OUTPUT")" "$(dirname -- "$CUBIN_OUTPUT")"

"$CLANG" --cuda-device-only --cuda-gpu-arch=sm_86 -nocudainc -nocudalib \
    '-D__global__=__attribute__((global))' \
    '-D__shared__=__attribute__((shared))' \
    -include __clang_cuda_builtin_vars.h -I "$SCRIPT_DIR" \
    -O2 -ffp-contract=off -S -emit-llvm \
    "$SCRIPT_DIR/complex_ungqr.cu" -o "$TEMP_DIR/device.ll"
"$LLC" -march=nvptx64 -mcpu=sm_86 -mattr=+ptx80 -O=2 \
    "$TEMP_DIR/device.ll" -o "$TEMP_DIR/complex_ungqr.ptx"

if grep -Eq '^([[:space:]]*\.extern|[[:space:]]*\.callprototype|[[:space:]]*call([[:space:].]|$))|\.local|%SP' \
    "$TEMP_DIR/complex_ungqr.ptx"; then
    echo "complex UNGQR PTX unexpectedly has external calls or local memory" >&2
    exit 1
fi

"$PTXJIT" "$NVJITLINK" "$TEMP_DIR/complex_ungqr.ptx" \
    "$TEMP_DIR/complex_ungqr.sm_86.cubin"
for entry in nvk_cusolver_cungqr_copy nvk_cusolver_zungqr_copy; do
    python3 "$SCRIPT_DIR/../cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 32 \
        --ptx "$TEMP_DIR/complex_ungqr.ptx" \
        --cubin "$TEMP_DIR/complex_ungqr.sm_86.cubin"
done
for entry in nvk_cusolver_cungqr nvk_cusolver_zungqr; do
    python3 "$SCRIPT_DIR/../cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 48 \
        --ptx "$TEMP_DIR/complex_ungqr.ptx" \
        --cubin "$TEMP_DIR/complex_ungqr.sm_86.cubin"
done

cp "$TEMP_DIR/complex_ungqr.ptx" "$PTX_OUTPUT"
cp "$TEMP_DIR/complex_ungqr.sm_86.cubin" "$CUBIN_OUTPUT"
shasum -a 256 "$PTX_OUTPUT" "$CUBIN_OUTPUT"
