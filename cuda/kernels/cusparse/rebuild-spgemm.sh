#!/bin/sh
set -eu
script_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
: "${PTXJIT:?set PTXJIT to the SDK ptxjit executable}"
: "${NVJITLINK:?set NVJITLINK to libnvJitLink.so.12}"
output_dir=${1:-$script_dir}
tmp=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cusparse-spgemm.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT HUP INT TERM

"${CLANG:?set CLANG to an LLVM clang with the CUDA frontend}" \
    --cuda-device-only --cuda-gpu-arch=sm_86 -nocudainc -nocudalib \
    '-D__global__=__attribute__((global))' '-D__device__=__attribute__((device))' \
    '-D__forceinline__=inline' -include __clang_cuda_builtin_vars.h \
    -I "$script_dir" -O2 -ffp-contract=off -S -emit-llvm \
    "$script_dir/spgemm.cu" -o "$tmp/spgemm.ll"
"${LLC:?set LLC to LLVM llc with NVPTX support}" \
    -march=nvptx64 -mcpu=sm_86 -mattr=+ptx71 -O=2 \
    "$tmp/spgemm.ll" -o "$tmp/spgemm.ptx"
grep -Fqx '.version 7.1' "$tmp/spgemm.ptx"
grep -Fqx '.target sm_86' "$tmp/spgemm.ptx"
if grep -Eq '\.local|%SP|^[[:space:]]*\.extern' "$tmp/spgemm.ptx"; then
    echo 'SpGEMM PTX has local storage or unresolved external symbols' >&2
    exit 1
fi
"$PTXJIT" "$NVJITLINK" "$tmp/spgemm.ptx" "$tmp/spgemm.sm_86.cubin"
python3 "$script_dir/../cublaslt/verify_cubin.py" \
    --entry nvk_cusparse_spgemm --parameter-size 248 \
    --ptx "$tmp/spgemm.ptx" --cubin "$tmp/spgemm.sm_86.cubin"
mkdir -p "$output_dir"
cp "$tmp/spgemm.ptx" "$tmp/spgemm.sm_86.cubin" "$output_dir/"
shasum -a 256 "$output_dir/spgemm.ptx" "$output_dir/spgemm.sm_86.cubin"
