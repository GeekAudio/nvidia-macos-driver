#!/bin/sh
set -eu

if [ "$#" -lt 2 ] || [ "$#" -gt 3 ]; then
    echo "usage: $0 <ptxjit> <libnvJitLink.so.12> [output-directory]" >&2
    exit 2
fi

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
OUTPUT_DIR=${3:-"$SCRIPT_DIR"}
mkdir -p "$OUTPUT_DIR"
PTX="$OUTPUT_DIR/gemm_batched_ptrarray.ptx"
CUBIN="$OUTPUT_DIR/gemm_batched_ptrarray.sm_86.cubin"

"$SCRIPT_DIR/build_ptrarray_ptx.sh" "$PTX"
"$SCRIPT_DIR/build_ptrarray_cubin.sh" "$1" "$2" "$CUBIN" "$PTX"
