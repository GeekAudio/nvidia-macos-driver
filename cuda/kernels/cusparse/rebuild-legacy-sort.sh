#!/bin/sh
set -eu
script_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
: "${PTXJIT:?set PTXJIT to the SDK ptxjit executable}"
: "${NVJITLINK:?set NVJITLINK to libnvJitLink.so.12}"
output_dir=${1:-$script_dir}
tmp=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cusparse-sort.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT HUP INT TERM

"${CLANG:-clang}" --cuda-device-only --cuda-gpu-arch=sm_86 -nocudainc -nocudalib \
    '-D__global__=__attribute__((global))' '-D__device__=__attribute__((device))' \
    -include __clang_cuda_builtin_vars.h \
    -I "$script_dir" -O2 -S -emit-llvm "$script_dir/legacy_sort.cu" \
    -o "$tmp/legacy_sort.ll"
"${LLC:-llc}" -march=nvptx64 -mcpu=sm_86 -mattr=+ptx71 -O=2 \
    "$tmp/legacy_sort.ll" -o "$tmp/legacy_sort.ptx"
if grep -Eq '\.local|%SP' "$tmp/legacy_sort.ptx"; then
    echo 'COO sort PTX unexpectedly uses thread-local storage' >&2
    exit 1
fi
"$PTXJIT" "$NVJITLINK" "$tmp/legacy_sort.ptx" "$tmp/legacy_sort.sm_86.cubin"
python3 "$script_dir/../cublaslt/verify_cubin.py" \
    --entry nvk_cusparse_coosort_merge_pass --parameter-size 64 \
    --ptx "$tmp/legacy_sort.ptx" --cubin "$tmp/legacy_sort.sm_86.cubin"
python3 "$script_dir/../cublaslt/verify_cubin.py" \
    --entry nvk_cusparse_csrsort_merge_pass --parameter-size 64 \
    --ptx "$tmp/legacy_sort.ptx" --cubin "$tmp/legacy_sort.sm_86.cubin"
mkdir -p "$output_dir"
cp "$tmp/legacy_sort.ptx" "$tmp/legacy_sort.sm_86.cubin" "$output_dir/"
