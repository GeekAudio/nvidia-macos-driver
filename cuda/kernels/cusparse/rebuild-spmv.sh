#!/bin/sh
set -eu
script_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
: "${PTXJIT:?set PTXJIT to the SDK ptxjit executable}"
: "${NVJITLINK:?set NVJITLINK to libnvJitLink.so.12}"
output_dir=${1:-$script_dir}
case ${2:-spmv} in
    spmv) kernel=spmv; parameter_size=120 ;;
    spmm) kernel=spmm; parameter_size=200 ;;
    *) echo 'expected spmv or spmm' >&2; exit 2 ;;
esac
tmp=$(mktemp -d "${TMPDIR:-/tmp}/nvk-spmv.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT HUP INT TERM

"${CLANG:-clang}" --cuda-device-only --cuda-gpu-arch=sm_86 -nocudainc -nocudalib \
    '-D__global__=__attribute__((global))' -include __clang_cuda_builtin_vars.h \
    -O2 -ffp-contract=off -S -emit-llvm "$script_dir/$kernel.cu" -o "$tmp/device.ll"
"${LLC:-llc}" -march=nvptx64 -mcpu=sm_86 -mattr=+ptx71 -O=2 "$tmp/device.ll" -o "$tmp/$kernel.ptx"
# Keep scalar selection from becoming a load through a thread-local pointer.
if grep -Eq '\.local|%SP' "$tmp/$kernel.ptx"; then
    echo "$kernel PTX unexpectedly uses thread-local storage" >&2
    exit 1
fi
"$PTXJIT" "$NVJITLINK" "$tmp/$kernel.ptx" "$tmp/$kernel.sm_86.cubin"
python3 "$script_dir/../cublaslt/verify_cubin.py" --entry "nvk_cusparse_$kernel" \
    --parameter-size "$parameter_size" --ptx "$tmp/$kernel.ptx" --cubin "$tmp/$kernel.sm_86.cubin"
mkdir -p "$output_dir"
cp "$tmp/$kernel.ptx" "$tmp/$kernel.sm_86.cubin" "$output_dir/"
