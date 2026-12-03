#!/bin/sh
set -eu

script_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
repo_root=$(CDPATH='' cd -- "$script_dir/../../.." && pwd -P)
kernel_name=conv2d_backward_fft_f32
PTX_OUTPUT=${PTX_OUTPUT:-"$script_dir/$kernel_name.ptx"}
CUBIN_OUTPUT=${CUBIN_OUTPUT:-"$script_dir/$kernel_name.sm_86.cubin"}

verify_artifacts() {
    ptx=$1
    cubin=$2
    grep -Fqx '.version 7.1' "$ptx"
    grep -Fqx '.target sm_86' "$ptx"
    if grep -Eq '^[[:space:]]*(call([[:space:].]|$)|\.extern|\.callprototype)|%SP|\.local([[:space:].]|$)' "$ptx"; then
        echo "Backward FFT PTX uses unsupported calls, external symbols, or stack storage" >&2
        return 1
    fi
    for operation in prepare_dy_tile prepare_filter_tile accumulate_product add_dx_tile; do
        python3 "$script_dir/../cublaslt/verify_cubin.py" \
            --entry "nvk_cudnn_conv2d_backward_fft_"$operation"_f32_v1" \
            --parameter-size 288 --ptx "$ptx" --cubin "$cubin"
    done
    shasum -a 256 "$ptx" "$cubin"
}

case "$#" in
    0) ;;
    1)
        if [ "$1" = '--verify' ]; then
            verify_artifacts "$PTX_OUTPUT" "$CUBIN_OUTPUT"
            exit 0
        fi
        echo "Usage: $0 [--verify]" >&2
        exit 2
        ;;
    *)
        echo "Usage: $0 [--verify]" >&2
        exit 2
        ;;
esac

LLVM_BIN=${CUDA_LLVM_TOOLCHAIN_BIN:-"$HOME/Library/Application Support/GeekAudio/CUDA-LLVM-Toolchain/prefix/bin"}
CLANG=${CLANG:-"$LLVM_BIN/clang"}
LLC=${LLC:-"$LLVM_BIN/llc"}
PTXJIT=${PTXJIT:-"$repo_root/cuda/build/ptxjit"}
NVJITLINK=${NVJITLINK:-"$repo_root/cuda/build/nvvm-probe/libnvJitLink.so.12"}

if [ ! -x "$PTXJIT" ] || [ ! -f "$NVJITLINK" ]; then
    echo 'Set PTXJIT to the built SDK helper and NVJITLINK to the NVIDIA device linker' >&2
    exit 1
fi

temporary_dir=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cudnn-backward-fft.XXXXXXXX")
trap 'rm -rf "$temporary_dir"' EXIT HUP INT TERM
ptx="$temporary_dir/$kernel_name.ptx"
cubin="$temporary_dir/$kernel_name.sm_86.cubin"

"$CLANG" --cuda-device-only --cuda-gpu-arch=sm_86 -nocudainc -nocudalib \
    '-D__global__=__attribute__((global))' \
    -include __clang_cuda_builtin_vars.h -I "$script_dir" \
    -O2 -ffp-contract=off -S -emit-llvm \
    "$script_dir/$kernel_name.cu" -o "$temporary_dir/device.ll"
"$LLC" -march=nvptx64 -mcpu=sm_86 -mattr=+ptx71 -O=2 \
    "$temporary_dir/device.ll" -o "$ptx"
"$PTXJIT" "$NVJITLINK" "$ptx" "$cubin"
verify_artifacts "$ptx" "$cubin"

mkdir -p "$(dirname -- "$PTX_OUTPUT")" "$(dirname -- "$CUBIN_OUTPUT")"
cp "$ptx" "$PTX_OUTPUT"
cp "$cubin" "$CUBIN_OUTPUT"
