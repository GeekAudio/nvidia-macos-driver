#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
REPO_ROOT=$(CDPATH='' cd -- "$SCRIPT_DIR/../../.." && pwd -P)
TOOLCHAIN_BIN=${CUDA_LLVM_TOOLCHAIN_BIN:-"${HOME}/Library/Application Support/GeekAudio/CUDA-LLVM-Toolchain/prefix/bin"}
CLANG=${CLANG:-"$TOOLCHAIN_BIN/clang"}
LLC=${LLC:-"$TOOLCHAIN_BIN/llc"}
PTXJIT=${PTXJIT:-"$REPO_ROOT/cuda/build/ptxjit"}
if [ -z "${NVJITLINK:-}" ]; then
    NVJITLINK="$REPO_ROOT/cuda/build/nvvm-probe/libnvJitLink.so.12"
    if [ ! -f "$NVJITLINK" ] &&
       [ -f "${HOME}/Library/Caches/GeekAudio/NVK-CUDA/nvJitLink-12.9.86/libnvJitLink.so.12" ]; then
        NVJITLINK="${HOME}/Library/Caches/GeekAudio/NVK-CUDA/nvJitLink-12.9.86/libnvJitLink.so.12"
    fi
fi
PYTHON=${PYTHON:-python3}
OUTPUT_DIR=${1:-$SCRIPT_DIR}
PARAMETER_BYTES=832
TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cudnn-sdpa-backward.XXXXXX")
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
        "$SCRIPT_DIR/sdpa_backward.cu" -o "$dir/device.ll"
    "$LLC" -march=nvptx64 -mcpu=sm_86 -mattr=+ptx71 -O=2 \
        "$dir/device.ll" -o "$dir/sdpa_backward.ptx"
    grep -Fqx '.version 7.1' "$dir/sdpa_backward.ptx"
    grep -Fqx '.target sm_86' "$dir/sdpa_backward.ptx"
    if grep -Eq '^[[:space:]]*call([[:space:].]|$)|^[[:space:]]*\.extern|^[[:space:]]*\.callprototype' \
        "$dir/sdpa_backward.ptx"; then
        echo "SDPA PTX contains calls or unresolved external symbols" >&2
        exit 1
    fi
    if grep -Eq '^[[:space:]]*\.local[[:space:]]' "$dir/sdpa_backward.ptx"; then
        echo "SDPA PTX uses a private stack" >&2
        exit 1
    fi
    "$PTXJIT" "$NVJITLINK" "$dir/sdpa_backward.ptx" \
        "$dir/sdpa_backward.sm_86.cubin"
    for role in q k v; do
        "$PYTHON" "$SCRIPT_DIR/../cublaslt/verify_cubin.py" \
            --entry "nvk_cudnn_sdpa_backward_$role" --parameter-size "$PARAMETER_BYTES" \
            --ptx "$dir/sdpa_backward.ptx" --cubin "$dir/sdpa_backward.sm_86.cubin"
    done
    for role in q_bias k_bias v_bias dbias; do
        "$PYTHON" "$SCRIPT_DIR/../cublaslt/verify_cubin.py" \
            --entry "nvk_cudnn_sdpa_backward_${role}_v1" --parameter-size 952 \
            --ptx "$dir/sdpa_backward.ptx" --cubin "$dir/sdpa_backward.sm_86.cubin"
    done
    "$PYTHON" "$SCRIPT_DIR/../cublaslt/verify_cubin.py" \
        --entry nvk_cudnn_sdpa_backward_dsink_v1 --parameter-size 992 \
        --ptx "$dir/sdpa_backward.ptx" --cubin "$dir/sdpa_backward.sm_86.cubin"
}

build_once "$TEMP_DIR/first"
build_once "$TEMP_DIR/second"
cmp "$TEMP_DIR/first/sdpa_backward.ptx" "$TEMP_DIR/second/sdpa_backward.ptx"
cmp "$TEMP_DIR/first/sdpa_backward.sm_86.cubin" "$TEMP_DIR/second/sdpa_backward.sm_86.cubin"

mkdir -p "$OUTPUT_DIR"
cp "$TEMP_DIR/first/sdpa_backward.ptx" \
    "$TEMP_DIR/first/sdpa_backward.sm_86.cubin" "$OUTPUT_DIR/"
shasum -a 256 "$OUTPUT_DIR/sdpa_backward.ptx" \
    "$OUTPUT_DIR/sdpa_backward.sm_86.cubin"
