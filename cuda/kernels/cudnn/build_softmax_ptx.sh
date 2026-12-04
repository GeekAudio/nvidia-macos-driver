#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
CLANG=${CLANG:-clang}
LLC=${LLC:-llc}
if [ "$#" -eq 0 ]; then
    SOURCE="$SCRIPT_DIR/softmax_f32.cu"
    OUTPUT="$SCRIPT_DIR/softmax_f32.ptx"
elif [ "$#" -eq 2 ]; then
    SOURCE=$1
    OUTPUT=$2
else
    echo "usage: $0 [source.cu output.ptx]" >&2
    exit 2
fi

TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cudnn-softmax-ptx.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM
mkdir -p "$(dirname "$OUTPUT")"

"$CLANG" --cuda-device-only --cuda-gpu-arch=sm_86 -nocudainc -nocudalib \
    '-D__global__=__attribute__((global))' '-D__shared__=__attribute__((shared))' \
    -include __clang_cuda_builtin_vars.h \
    -I "$SCRIPT_DIR" -O2 -S -emit-llvm "$SOURCE" -o "$TEMP_DIR/device.ll"
"$LLC" -march=nvptx64 -mcpu=sm_86 -mattr=+ptx71 -O=2 \
    "$TEMP_DIR/device.ll" -o "$OUTPUT"
grep -Fqx '.target sm_86' "$OUTPUT"
assert_entry_abi() {
    entry=$1
    size=$2
    grep -Eq "^[[:space:]]*\\.visible[[:space:]]+\\.entry[[:space:]]+$entry[[:space:]]*\\(" "$OUTPUT"
    grep -Fq "$entry""_param_0[$size]" "$OUTPUT"
}

assert_entry_abi nvk_cudnn_softmax_v2 160
assert_entry_abi nvk_cudnn_graph_softmax_fwd_v1 232
assert_entry_abi nvk_cudnn_graph_softmax_sink_fwd_v1 248
shasum -a 256 "$OUTPUT"
