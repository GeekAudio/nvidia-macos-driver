#!/bin/sh
set -eu

if [ "$#" -lt 2 ] || [ "$#" -gt 4 ]; then
    echo "usage: $0 <ptxjit> <libnvJitLink.so.12> [output.cubin [input.ptx]]" >&2
    exit 2
fi

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
PTXJIT=$1
NVJITLINK=$2
OUTPUT=${3:-"$SCRIPT_DIR/gemm.sm_86.cubin"}
PTX_INPUT=${4:-"$SCRIPT_DIR/gemm.ptx"}

# ptxjit is a macOS process that loads nvJitLink through its ELF loader. A
# caller may have DYLD_LIBRARY_PATH set only to load its local LLVM/llc; do not
# let those libraries shadow macOS dependencies used by ptxjit.
DYLD_LIBRARY_PATH= "$PTXJIT" "$NVJITLINK" "$PTX_INPUT" "$OUTPUT"
python3 "$SCRIPT_DIR/verify_cubin.py" --ptx "$PTX_INPUT" --cubin "$OUTPUT"
shasum -a 256 "$OUTPUT"
