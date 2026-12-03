#!/bin/sh
set -eu

script_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
output_dir=${1:-$script_dir}
: "${PTXJIT:?set PTXJIT to the SDK ptxjit executable}"
: "${NVJITLINK:?set NVJITLINK to libnvJitLink.so.12}"
work=$(mktemp -d "${TMPDIR:-/tmp}/nvk-bsrmm.XXXXXXXX")
trap 'rm -rf "$work"' EXIT HUP INT TERM
fixture="$work/bsrmm_expand.sm_86"

"${CLANG:-clang}" --cuda-device-only --cuda-gpu-arch=sm_86 -nocudainc -nocudalib \
    '-D__global__=__attribute__((global))' '-D__device__=__attribute__((device))' \
    -include __clang_cuda_builtin_vars.h -O2 -S -emit-llvm \
    "$script_dir/bsrmm_expand.cu" -o "$work/device.ll"
"${LLC:-llc}" -march=nvptx64 -mcpu=sm_86 -mattr=+ptx71 -O=2 \
    "$work/device.ll" -o "$fixture.ptx"
if grep -Eq '\.local|%SP|^\s*\.extern' "$fixture.ptx"; then
    echo 'BSRMM PTX uses unsupported local storage or external symbols' >&2
    exit 1
fi
"$PTXJIT" "$NVJITLINK" "$fixture.ptx" "$fixture.cubin"
for spec in validate_row_offsets:8,8,4,4,4 expand_row_offsets:8,8,8,4,4,4,4 \
    expand_values_f32:8,8,8,8,8,8,8,4,4,4,4,4,4 \
    expand_values_f64:8,8,8,8,8,8,8,4,4,4,4,4,4; do
    python3 "$script_dir/../cublaslt/verify_cubin.py" \
        --entry "nvk_cusparse_bsrmm_${spec%:*}" --scalar-widths "${spec#*:}" \
        --ptx "$fixture.ptx" --cubin "$fixture.cubin"
done
for precision in f32 f64 c32 c64; do
    python3 "$script_dir/../cublaslt/verify_cubin.py" \
        --entry "nvk_cusparse_bsr_product_$precision" --parameter-size 128 \
        --ptx "$fixture.ptx" --cubin "$fixture.cubin"
done
mkdir -p "$output_dir"
cp "$fixture.ptx" "$fixture.cubin" "$output_dir/"
