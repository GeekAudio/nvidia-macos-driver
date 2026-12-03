#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
REPO_ROOT=$(CDPATH='' cd -- "$SCRIPT_DIR/../../.." && pwd -P)
TOOLCHAIN="$HOME/Library/Application Support/GeekAudio/CUDA-LLVM-Toolchain/prefix/bin"
CLANG=${CLANG:-"$TOOLCHAIN/clang"}
LLC=${LLC:-"$TOOLCHAIN/llc"}
PTXJIT=${PTXJIT:-"$REPO_ROOT/cuda/build/ptxjit"}
NVJITLINK=${NVJITLINK:-"$REPO_ROOT/cuda/build/nvvm-probe/libnvJitLink.so.12"}
PTX_OUTPUT=${PTX_OUTPUT:-"$SCRIPT_DIR/gesvdj.ptx"}
CUBIN_OUTPUT=${CUBIN_OUTPUT:-"$SCRIPT_DIR/gesvdj.sm_86.cubin"}

for tool in "$CLANG" "$LLC" "$PTXJIT"; do
    test -x "$tool" || { echo "missing executable: $tool" >&2; exit 1; }
done
test -f "$NVJITLINK" || { echo "missing nvJitLink library: $NVJITLINK" >&2; exit 1; }

TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cusolver-gesvdj.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM
mkdir -p "$(dirname -- "$PTX_OUTPUT")" "$(dirname -- "$CUBIN_OUTPUT")"

"$CLANG" --cuda-device-only --cuda-gpu-arch=sm_86 -nocudainc -nocudalib \
    '-D__global__=__attribute__((global))' \
    '-D__shared__=__attribute__((shared))' \
    -include __clang_cuda_builtin_vars.h -I "$SCRIPT_DIR" \
    -O2 -ffp-contract=off -S -emit-llvm \
    "$SCRIPT_DIR/gesvdj.cu" -o "$TEMP_DIR/device.ll"
"$LLC" -march=nvptx64 -mcpu=sm_86 -mattr=+ptx80 -O=2 \
    "$TEMP_DIR/device.ll" -o "$TEMP_DIR/gesvdj.ptx"

if grep -Eq '^([[:space:]]*\.extern|[[:space:]]*\.callprototype|[[:space:]]*call([[:space:].]|$))|\.local|%SP' \
    "$TEMP_DIR/gesvdj.ptx"; then
    echo "gesvdj PTX unexpectedly has external calls or thread-local memory" >&2
    exit 1
fi

"$PTXJIT" "$NVJITLINK" "$TEMP_DIR/gesvdj.ptx" "$TEMP_DIR/gesvdj.sm_86.cubin"
for entry in nvk_cusolver_sgesvdj_compute nvk_cusolver_dgesvdj_compute \
             nvk_cusolver_cgesvdj_compute nvk_cusolver_zgesvdj_compute \
             nvk_cusolver_sgesvdj_finish nvk_cusolver_dgesvdj_finish \
             nvk_cusolver_cgesvdj_finish nvk_cusolver_zgesvdj_finish; do
    python3 "$SCRIPT_DIR/../cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 160 \
        --ptx "$TEMP_DIR/gesvdj.ptx" --cubin "$TEMP_DIR/gesvdj.sm_86.cubin"
done

cp "$TEMP_DIR/gesvdj.ptx" "$PTX_OUTPUT"
cp "$TEMP_DIR/gesvdj.sm_86.cubin" "$CUBIN_OUTPUT"
shasum -a 256 "$PTX_OUTPUT" "$CUBIN_OUTPUT"
