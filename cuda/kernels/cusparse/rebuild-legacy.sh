#!/bin/sh
set -eu
script_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
: "${PTXJIT:?set PTXJIT to the SDK ptxjit executable}"
: "${NVJITLINK:?set NVJITLINK to libnvJitLink.so.12}"
output_dir=${1:-$script_dir}
tmp=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cusparse-legacy.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT HUP INT TERM

"${CLANG:-clang}" --cuda-device-only --cuda-gpu-arch=sm_86 -nocudainc -nocudalib \
    '-D__global__=__attribute__((global))' '-D__device__=__attribute__((device))' \
    -include __clang_cuda_builtin_vars.h \
    -I "$script_dir" -O2 -S -emit-llvm "$script_dir/legacy.cu" -o "$tmp/legacy.ll"
"${LLC:-llc}" -march=nvptx64 -mcpu=sm_86 -mattr=+ptx71 -O=2 \
    "$tmp/legacy.ll" -o "$tmp/legacy.ptx"
if grep -Eq '\.local|%SP' "$tmp/legacy.ptx"; then
    echo 'legacy PTX unexpectedly uses thread-local storage' >&2
    exit 1
fi
"$PTXJIT" "$NVJITLINK" "$tmp/legacy.ptx" "$tmp/legacy.sm_86.cubin"
for spec in identity_permutation:16 xcoo2csr:32 csrgeam2_count:64 csrgeam2_scan:32 \
    scsrgeam2:152 dcsrgeam2:152 ccsrgeam2:152 zcsrgeam2:152; do
    python3 "$script_dir/../cublaslt/verify_cubin.py" \
        --entry "nvk_cusparse_${spec%:*}" --parameter-size "${spec#*:}" \
        --ptx "$tmp/legacy.ptx" --cubin "$tmp/legacy.sm_86.cubin"
done
mkdir -p "$output_dir"
cp "$tmp/legacy.ptx" "$tmp/legacy.sm_86.cubin" "$output_dir/"
