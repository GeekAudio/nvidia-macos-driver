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
OUTPUT_DIR=${1:-"$SCRIPT_DIR"}
TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cublas-vectors-double.XXXXXX")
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

"$CLANG" --cuda-device-only --cuda-gpu-arch=sm_86 -nocudainc -nocudalib \
    '-D__global__=__attribute__((global))' \
    '-D__device__=__attribute__((device))' \
    '-D__forceinline__=inline' \
    -include __clang_cuda_builtin_vars.h -I "$SCRIPT_DIR" \
    -O2 -ffp-contract=off -S -emit-llvm "$SCRIPT_DIR/vectors_double.cu" \
    -o "$TEMP_DIR/device.ll"
"$LLC" -march=nvptx64 -mcpu=sm_86 -mattr=+ptx71 -O=2 \
    "$TEMP_DIR/device.ll" -o "$TEMP_DIR/vectors_double.ptx"
grep -Fqx '.version 7.1' "$TEMP_DIR/vectors_double.ptx"
grep -Fqx '.target sm_86' "$TEMP_DIR/vectors_double.ptx"
if grep -Eq '^[[:space:]]*\.local|%SP' "$TEMP_DIR/vectors_double.ptx"; then
    echo "cuBLAS FP64 vector PTX unexpectedly uses thread-local storage" >&2
    exit 1
fi
if grep -Eq '^[[:space:]]*call([[:space:].]|$)|^[[:space:]]*\.extern|^[[:space:]]*\.callprototype' \
    "$TEMP_DIR/vectors_double.ptx"; then
    echo "cuBLAS FP64 vector PTX contains calls or unresolved external symbols" >&2
    exit 1
fi
"$PTXJIT" "$NVJITLINK" "$TEMP_DIR/vectors_double.ptx" \
    "$TEMP_DIR/vectors_double.sm_86.cubin"
"$PYTHON" "$SCRIPT_DIR/../cublaslt/verify_cubin.py" \
    --entry nvk_cublas_vector_f64_host --parameter-size 40 \
    --ptx "$TEMP_DIR/vectors_double.ptx" --cubin "$TEMP_DIR/vectors_double.sm_86.cubin"
"$PYTHON" "$SCRIPT_DIR/../cublaslt/verify_cubin.py" \
    --entry nvk_cublas_vector_f64_device --parameter-size 40 \
    --ptx "$TEMP_DIR/vectors_double.ptx" --cubin "$TEMP_DIR/vectors_double.sm_86.cubin"
"$PYTHON" "$SCRIPT_DIR/../cublaslt/verify_cubin.py" \
    --entry nvk_cublas_gemv_f64_host --parameter-size 64 \
    --ptx "$TEMP_DIR/vectors_double.ptx" --cubin "$TEMP_DIR/vectors_double.sm_86.cubin"
"$PYTHON" "$SCRIPT_DIR/../cublaslt/verify_cubin.py" \
    --entry nvk_cublas_gemv_f64_device --parameter-size 64 \
    --ptx "$TEMP_DIR/vectors_double.ptx" --cubin "$TEMP_DIR/vectors_double.sm_86.cubin"
mkdir -p "$OUTPUT_DIR"
cp "$TEMP_DIR/vectors_double.ptx" "$TEMP_DIR/vectors_double.sm_86.cubin" "$OUTPUT_DIR/"
shasum -a 256 "$OUTPUT_DIR/vectors_double.ptx" "$OUTPUT_DIR/vectors_double.sm_86.cubin"
