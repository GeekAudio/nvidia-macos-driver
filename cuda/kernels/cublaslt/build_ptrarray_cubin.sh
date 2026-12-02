#!/bin/sh
set -eu

if [ "$#" -lt 2 ] || [ "$#" -gt 4 ]; then
    echo "usage: $0 <ptxjit> <libnvJitLink.so.12> [output.cubin [input.ptx]]" >&2
    exit 2
fi

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
PTXJIT=$1
NVJITLINK=$2
OUTPUT=${3:-"$SCRIPT_DIR/gemm_batched_ptrarray.sm_86.cubin"}
PTX_INPUT=${4:-"$SCRIPT_DIR/gemm_batched_ptrarray.ptx"}

# ptxjit is a macOS process using nvJitLink through its ELF loader. Clear a
# compiler-only DYLD_LIBRARY_PATH so it cannot shadow macOS host libraries.
DYLD_LIBRARY_PATH= "$PTXJIT" "$NVJITLINK" "$PTX_INPUT" "$OUTPUT"
python3 "$SCRIPT_DIR/verify_cubin.py" \
    --entry nvk_cublas_gemm_batched_ptrarray --parameter-size 80 \
    --ptx "$PTX_INPUT" --cubin "$OUTPUT"
shasum -a 256 "$OUTPUT"
