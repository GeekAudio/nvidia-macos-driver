#!/bin/sh
set -eu

if [ "$#" -lt 2 ] || [ "$#" -gt 4 ]; then
    echo "usage: $0 <ptxjit> <libnvJitLink.so.12> [output.cubin [input.ptx]]" >&2
    exit 2
fi

SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
PTXJIT=$1
NVJITLINK=$2
OUTPUT=${3:-"$SCRIPT_DIR/pointwise_f32.sm_86.cubin"}
PTX_INPUT=${4:-"$SCRIPT_DIR/pointwise_f32.ptx"}

"$PTXJIT" "$NVJITLINK" "$PTX_INPUT" "$OUTPUT"

MAGIC=$(od -An -N6 -tx1 "$OUTPUT" | tr -d ' \n')
MACHINE=$(od -An -j18 -N2 -tx1 "$OUTPUT" | tr -d ' \n')
SM_FLAG=$(od -An -j50 -N1 -tu1 "$OUTPUT" | tr -d ' \n')

[ "$MAGIC" = "7f454c460201" ] || {
    echo "output is not a little-endian ELF64 cubin" >&2
    exit 1
}
[ "$MACHINE" = "be00" ] || {
    echo "ELF machine is not NVIDIA CUDA" >&2
    exit 1
}
[ "$SM_FLAG" = "86" ] || {
    echo "ELF architecture is sm_$SM_FLAG, expected sm_86" >&2
    exit 1
}

shasum -a 256 "$OUTPUT"
