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
OUTPUT_DIR=${1:-$SCRIPT_DIR}
PARAMETER_BYTES=456
TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cudnn-norm-backward.XXXXXX")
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

build_once() {
    dir=$1
    mkdir -p "$dir"
    "$CLANG" --cuda-device-only --cuda-gpu-arch=sm_86 -nocudainc -nocudalib \
        '-D__global__=__attribute__((global))' \
        -include __clang_cuda_builtin_vars.h -I "$SCRIPT_DIR" \
        -O2 -ffp-contract=off -S -emit-llvm \
        "$SCRIPT_DIR/norm_backward.cu" -o "$dir/device.ll"
    "$LLC" -march=nvptx64 -mcpu=sm_86 -mattr=+ptx71 -O=2 \
        "$dir/device.ll" -o "$dir/norm_backward.ptx"
    grep -Fqx '.version 7.1' "$dir/norm_backward.ptx"
    grep -Fqx '.target sm_86' "$dir/norm_backward.ptx"
    for entry in nvk_cudnn_norm_backward_data nvk_cudnn_norm_backward_affine; do
        if ! grep -Eq "^[[:space:]]*\\.visible[[:space:]]+\\.entry[[:space:]]+$entry[[:space:]]*\\(" \
            "$dir/norm_backward.ptx"; then
            echo "normalization backward PTX is missing entry: $entry" >&2
            exit 1
        fi
    done
    if grep -Eq '^[[:space:]]*call([[:space:].]|$)|^[[:space:]]*\.extern|^[[:space:]]*\.callprototype' \
        "$dir/norm_backward.ptx"; then
        echo "normalization backward PTX contains calls or unresolved external symbols" >&2
        exit 1
    fi
    "$PTXJIT" "$NVJITLINK" "$dir/norm_backward.ptx" \
        "$dir/norm_backward.sm_86.cubin"
    for entry in nvk_cudnn_norm_backward_data nvk_cudnn_norm_backward_affine; do
        "$PYTHON" "$SCRIPT_DIR/../cublaslt/verify_cubin.py" \
            --entry "$entry" --parameter-size "$PARAMETER_BYTES" \
            --ptx "$dir/norm_backward.ptx" --cubin "$dir/norm_backward.sm_86.cubin"
    done
}

build_once "$TEMP_DIR/first"
build_once "$TEMP_DIR/second"
cmp "$TEMP_DIR/first/norm_backward.ptx" "$TEMP_DIR/second/norm_backward.ptx"
cmp "$TEMP_DIR/first/norm_backward.sm_86.cubin" \
    "$TEMP_DIR/second/norm_backward.sm_86.cubin"

mkdir -p "$OUTPUT_DIR"
cp "$TEMP_DIR/first/norm_backward.ptx" \
    "$TEMP_DIR/first/norm_backward.sm_86.cubin" "$OUTPUT_DIR/"
shasum -a 256 "$OUTPUT_DIR/norm_backward.ptx" \
    "$OUTPUT_DIR/norm_backward.sm_86.cubin"
