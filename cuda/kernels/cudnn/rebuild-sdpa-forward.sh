#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
REPO_ROOT=$(CDPATH='' cd -- "$SCRIPT_DIR/../../.." && pwd -P)
TOOLCHAIN_BIN=${CUDA_LLVM_TOOLCHAIN_BIN:-"${HOME}/Library/Application Support/GeekAudio/CUDA-LLVM-Toolchain/prefix/bin"}
CLANG=${CLANG:-"$TOOLCHAIN_BIN/clang"}
LLC=${LLC:-"$TOOLCHAIN_BIN/llc"}
PTXJIT=${PTXJIT:-"$REPO_ROOT/cuda/build/ptxjit"}
if [ -n "${NVJITLINK:-}" ]; then
    : # Preserve an explicit caller override.
elif [ -f "$REPO_ROOT/cuda/build/nvvm-probe/libnvJitLink.so.12" ]; then
    NVJITLINK="$REPO_ROOT/cuda/build/nvvm-probe/libnvJitLink.so.12"
else
    NVJITLINK="${HOME}/Library/Caches/GeekAudio/NVK-CUDA/nvJitLink-12.9.86/libnvJitLink.so.12"
fi
PYTHON=${PYTHON:-python3}
OUTPUT_DIR=${1:-$SCRIPT_DIR}
ENTRY=nvk_cudnn_sdpa_forward
PARAMETER_BYTES=576
BIAS_ENTRY=nvk_cudnn_sdpa_forward_bias_v1
BIAS_PARAMETER_BYTES=624
SINK_ENTRY=nvk_cudnn_sdpa_forward_sink_v1
SINK_PARAMETER_BYTES=640
TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cudnn-sdpa-forward.XXXXXX")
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
        "$SCRIPT_DIR/sdpa_forward.cu" -o "$dir/device.ll"
    "$LLC" -march=nvptx64 -mcpu=sm_86 -mattr=+ptx71 -O=2 \
        "$dir/device.ll" -o "$dir/sdpa_forward.ptx"
    grep -Fqx '.version 7.1' "$dir/sdpa_forward.ptx"
    grep -Fqx '.target sm_86' "$dir/sdpa_forward.ptx"
    if grep -Eq '^[[:space:]]*call([[:space:].]|$)|^[[:space:]]*\.extern|^[[:space:]]*\.callprototype' \
        "$dir/sdpa_forward.ptx"; then
        echo "SDPA PTX contains calls or unresolved external symbols" >&2
        exit 1
    fi
    if grep -Eq '^[[:space:]]*\.local[[:space:]]' "$dir/sdpa_forward.ptx"; then
        echo "SDPA PTX uses a private stack" >&2
        exit 1
    fi
    "$PTXJIT" "$NVJITLINK" "$dir/sdpa_forward.ptx" \
        "$dir/sdpa_forward.sm_86.cubin"
    "$PYTHON" "$SCRIPT_DIR/../cublaslt/verify_cubin.py" \
        --entry "$ENTRY" --parameter-size "$PARAMETER_BYTES" \
        --ptx "$dir/sdpa_forward.ptx" --cubin "$dir/sdpa_forward.sm_86.cubin"
    "$PYTHON" "$SCRIPT_DIR/../cublaslt/verify_cubin.py" \
        --entry "$BIAS_ENTRY" --parameter-size "$BIAS_PARAMETER_BYTES" \
        --ptx "$dir/sdpa_forward.ptx" --cubin "$dir/sdpa_forward.sm_86.cubin"
    "$PYTHON" "$SCRIPT_DIR/../cublaslt/verify_cubin.py" \
        --entry "$SINK_ENTRY" --parameter-size "$SINK_PARAMETER_BYTES" \
        --ptx "$dir/sdpa_forward.ptx" --cubin "$dir/sdpa_forward.sm_86.cubin"
}

build_once "$TEMP_DIR/first"
build_once "$TEMP_DIR/second"
cmp "$TEMP_DIR/first/sdpa_forward.ptx" "$TEMP_DIR/second/sdpa_forward.ptx"
cmp "$TEMP_DIR/first/sdpa_forward.sm_86.cubin" "$TEMP_DIR/second/sdpa_forward.sm_86.cubin"

mkdir -p "$OUTPUT_DIR"
cp "$TEMP_DIR/first/sdpa_forward.ptx" \
    "$TEMP_DIR/first/sdpa_forward.sm_86.cubin" "$OUTPUT_DIR/"
shasum -a 256 "$OUTPUT_DIR/sdpa_forward.ptx" \
    "$OUTPUT_DIR/sdpa_forward.sm_86.cubin"
