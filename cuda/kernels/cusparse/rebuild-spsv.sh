#!/bin/sh
set -eu
script_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
: "${PTXJIT:?set PTXJIT to the SDK ptxjit executable}"
: "${NVJITLINK:?set NVJITLINK to libnvJitLink.so.12}"
output_dir=${1:-$script_dir}
tmp=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cusparse-spsv.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT HUP INT TERM

"${CLANG:?set CLANG to an LLVM clang with the CUDA frontend}" \
    --cuda-device-only --cuda-gpu-arch=sm_86 -nocudainc -nocudalib \
    '-D__global__=__attribute__((global))' '-D__device__=__attribute__((device))' \
    '-D__forceinline__=inline' -include __clang_cuda_builtin_vars.h \
    -I "$script_dir" -O2 -ffp-contract=off -S -emit-llvm \
    "$script_dir/spsv.cu" -o "$tmp/spsv.ll"
"${LLC:?set LLC to LLVM llc with NVPTX support}" \
    -march=nvptx64 -mcpu=sm_86 -mattr=+ptx71 -O=2 \
    "$tmp/spsv.ll" -o "$tmp/spsv.ptx"
grep -Fqx '.version 7.1' "$tmp/spsv.ptx"
grep -Fqx '.target sm_86' "$tmp/spsv.ptx"
if grep -Eq '\.local|%SP|^[[:space:]]*\.extern' "$tmp/spsv.ptx"; then
    echo 'SpSV PTX has local storage or unresolved external symbols' >&2
    exit 1
fi
"$PTXJIT" "$NVJITLINK" "$tmp/spsv.ptx" "$tmp/spsv.sm_86.cubin"
for entry in nvk_cusparse_spsv_host nvk_cusparse_spsv_device; do
    python3 "$script_dir/../cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 96 \
        --ptx "$tmp/spsv.ptx" --cubin "$tmp/spsv.sm_86.cubin"
done
mkdir -p "$output_dir"
cp "$tmp/spsv.ptx" "$tmp/spsv.sm_86.cubin" "$output_dir/"
shasum -a 256 "$output_dir/spsv.ptx" "$output_dir/spsv.sm_86.cubin"
