#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
CLANG=${CLANG:-clang}
LLC=${LLC:-llc}
if [ "$#" -eq 0 ]; then
    SOURCE="$SCRIPT_DIR/activation_f32.cu"
    OUTPUT="$SCRIPT_DIR/activation_f32.ptx"
elif [ "$#" -eq 2 ]; then
    SOURCE=$1
    OUTPUT=$2
else
    echo "usage: $0 [source.cu output.ptx]" >&2
    exit 2
fi

TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cudnn-activation-ptx.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM
mkdir -p "$(dirname "$OUTPUT")"

"$CLANG" --cuda-device-only --cuda-gpu-arch=sm_86 -nocudainc -nocudalib \
    '-D__global__=__attribute__((global))' \
    -include __clang_cuda_builtin_vars.h -I "$SCRIPT_DIR" \
    -O2 -ffp-contract=off -S -emit-llvm "$SOURCE" -o "$TEMP_DIR/device.ll"
"$LLC" -march=nvptx64 -mcpu=sm_86 -mattr=+ptx71 -O=2 \
    "$TEMP_DIR/device.ll" -o "$OUTPUT"
grep -Fqx '.target sm_86' "$OUTPUT"
grep -Eq '^[[:space:]]*\.visible[[:space:]]+\.entry[[:space:]]+nvk_cudnn_activation_v3' "$OUTPUT"
grep -Eq '^[[:space:]]*\.visible[[:space:]]+\.entry[[:space:]]+nvk_cudnn_activation_v4' "$OUTPUT"
grep -Eq '\.param[[:space:]]+\.align[[:space:]]+8[[:space:]]+\.b8[[:space:]]+[[:alnum:]_]+\[144\]' "$OUTPUT"
grep -Eq '\.param[[:space:]]+\.align[[:space:]]+8[[:space:]]+[[:alnum:]_]+\[160\]' "$OUTPUT"
shasum -a 256 "$OUTPUT"
