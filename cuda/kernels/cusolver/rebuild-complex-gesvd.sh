#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
REPO_ROOT=$(CDPATH='' cd -- "$SCRIPT_DIR/../../.." && pwd -P)
TOOLCHAIN="$HOME/Library/Application Support/GeekAudio/CUDA-LLVM-Toolchain/prefix/bin"
CLANG=${CLANG:-"$TOOLCHAIN/clang"}
LLC=${LLC:-"$TOOLCHAIN/llc"}
PTXJIT=${PTXJIT:-"$REPO_ROOT/cuda/build/ptxjit"}
NVJITLINK=${NVJITLINK:-"$REPO_ROOT/cuda/build/nvvm-probe/libnvJitLink.so.12"}
PTX_OUTPUT=${PTX_OUTPUT:-"$SCRIPT_DIR/complex_gesvd.ptx"}
CUBIN_OUTPUT=${CUBIN_OUTPUT:-"$SCRIPT_DIR/complex_gesvd.sm_86.cubin"}

for tool in "$CLANG" "$LLC" "$PTXJIT"; do
    test -x "$tool" || { echo "missing executable: $tool" >&2; exit 1; }
done
test -f "$NVJITLINK" || { echo "missing nvJitLink library: $NVJITLINK" >&2; exit 1; }

TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cusolver-complex-gesvd.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM
mkdir -p "$(dirname -- "$PTX_OUTPUT")" "$(dirname -- "$CUBIN_OUTPUT")"

"$CLANG" --cuda-device-only --cuda-gpu-arch=sm_86 -nocudainc -nocudalib \
    '-D__global__=__attribute__((global))' \
    '-D__shared__=__attribute__((shared))' \
    -include __clang_cuda_builtin_vars.h -I "$SCRIPT_DIR" \
    -O2 -ffp-contract=off -S -emit-llvm \
    "$SCRIPT_DIR/complex_gesvd.cu" -o "$TEMP_DIR/device.ll"
"$LLC" -march=nvptx64 -mcpu=sm_86 -mattr=+ptx80 -O=2 \
    "$TEMP_DIR/device.ll" -o "$TEMP_DIR/complex_gesvd.ptx"

if grep -Eq '^([[:space:]]*\.extern|[[:space:]]*\.callprototype|[[:space:]]*call([[:space:].]|$))|\.local|%SP' \
    "$TEMP_DIR/complex_gesvd.ptx"; then
    echo "complex GESVD PTX has external calls or thread-local storage" >&2
    exit 1
fi

"$PTXJIT" "$NVJITLINK" "$TEMP_DIR/complex_gesvd.ptx" \
    "$TEMP_DIR/complex_gesvd.sm_86.cubin"
for entry in nvk_cusolver_cgesvd nvk_cusolver_zgesvd; do
    python3 "$SCRIPT_DIR/../cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 88 \
        --ptx "$TEMP_DIR/complex_gesvd.ptx" \
        --cubin "$TEMP_DIR/complex_gesvd.sm_86.cubin"
done

cp "$TEMP_DIR/complex_gesvd.ptx" "$PTX_OUTPUT"
cp "$TEMP_DIR/complex_gesvd.sm_86.cubin" "$CUBIN_OUTPUT"
shasum -a 256 "$PTX_OUTPUT" "$CUBIN_OUTPUT"
