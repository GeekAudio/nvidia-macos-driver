#!/bin/sh
set -eu
script_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
: "${PTXJIT:?set PTXJIT to the SDK ptxjit executable}"
: "${NVJITLINK:?set NVJITLINK to libnvJitLink.so.12}"
output_dir=${1:-$script_dir}
selection=${2:-all}
case $selection in
    all) kernels='spmv_coo spmm_coo' ;;
    spmv_coo|spmm_coo) kernels=$selection ;;
    *) echo 'expected all, spmv_coo, or spmm_coo' >&2; exit 2 ;;
esac
tmp=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cusparse-coo.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT HUP INT TERM

for kernel in $kernels; do
    case $kernel in
        spmv_coo) entry=nvk_cusparse_spmv_coo; parameter_size=120 ;;
        spmm_coo) entry=nvk_cusparse_spmm_coo; parameter_size=200 ;;
    esac
    "${CLANG:-clang}" --cuda-device-only --cuda-gpu-arch=sm_86 -nocudainc -nocudalib \
        '-D__global__=__attribute__((global))' -include __clang_cuda_builtin_vars.h \
        -I "$script_dir" -O2 -ffp-contract=off -S -emit-llvm \
        "$script_dir/$kernel.cu" -o "$tmp/$kernel.ll"
    "${LLC:-llc}" -march=nvptx64 -mcpu=sm_86 -mattr=+ptx71 -O=2 \
        "$tmp/$kernel.ll" -o "$tmp/$kernel.ptx"
    if grep -Eq '\.local|%SP' "$tmp/$kernel.ptx"; then
        echo "$kernel PTX unexpectedly uses thread-local storage" >&2
        exit 1
    fi
    "$PTXJIT" "$NVJITLINK" "$tmp/$kernel.ptx" "$tmp/$kernel.sm_86.cubin"
    python3 "$script_dir/../cublaslt/verify_cubin.py" --entry "$entry" \
        --parameter-size "$parameter_size" --ptx "$tmp/$kernel.ptx" \
        --cubin "$tmp/$kernel.sm_86.cubin"
    mkdir -p "$output_dir"
    cp "$tmp/$kernel.ptx" "$tmp/$kernel.sm_86.cubin" "$output_dir/"
done
