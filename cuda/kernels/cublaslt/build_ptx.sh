#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
CLANG=${CLANG:-clang}
LLC=${LLC:-llc}
OUTPUT=${1:-"$SCRIPT_DIR/gemm.ptx"}
if [ "$#" -gt 1 ]; then
    echo "usage: $0 [output.ptx]" >&2
    exit 2
fi

TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cublaslt-ptx.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM
mkdir -p "$(dirname -- "$OUTPUT")"

"$CLANG" --cuda-device-only --cuda-gpu-arch=sm_86 -nocudainc -nocudalib \
    '-D__global__=__attribute__((global))' \
    -include __clang_cuda_builtin_vars.h -I "$SCRIPT_DIR" \
    -O2 -S -emit-llvm "$SCRIPT_DIR/gemm.cu" -o "$TEMP_DIR/device.ll"
"$LLC" -march=nvptx64 -mcpu=sm_86 -mattr=+ptx80 -O=2 \
    "$TEMP_DIR/device.ll" -o "$OUTPUT"

python3 "$SCRIPT_DIR/verify_cubin.py" --ptx "$OUTPUT"
shasum -a 256 "$OUTPUT"
