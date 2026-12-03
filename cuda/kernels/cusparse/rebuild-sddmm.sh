#!/bin/sh
set -eu
script_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
: "${PTXJIT:?set PTXJIT to the SDK ptxjit executable}"
: "${NVJITLINK:?set NVJITLINK to libnvJitLink.so.12}"
output_dir=${1:-$script_dir}
tmp=$(mktemp -d "${TMPDIR:-/tmp}/nvk-sddmm.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT HUP INT TERM

"${CLANG:-clang}" --cuda-device-only --cuda-gpu-arch=sm_86 -nocudainc -nocudalib \
    '-D__global__=__attribute__((global))' -include __clang_cuda_builtin_vars.h \
    -O2 -ffp-contract=off -S -emit-llvm "$script_dir/sddmm.cu" -o "$tmp/device.ll"
"${LLC:-llc}" -march=nvptx64 -mcpu=sm_86 -mattr=+ptx71 -O=2 "$tmp/device.ll" -o "$tmp/sddmm.ptx"
if grep -Eq '\.local|%SP' "$tmp/sddmm.ptx"; then
    echo 'sddmm PTX unexpectedly uses thread-local storage' >&2
    exit 1
fi
"$PTXJIT" "$NVJITLINK" "$tmp/sddmm.ptx" "$tmp/sddmm.sm_86.cubin"
python3 "$script_dir/../cublaslt/verify_cubin.py" --entry nvk_cusparse_sddmm \
    --parameter-size 176 --ptx "$tmp/sddmm.ptx" --cubin "$tmp/sddmm.sm_86.cubin"
mkdir -p "$output_dir"
cp "$tmp/sddmm.ptx" "$tmp/sddmm.sm_86.cubin" "$output_dir/"
