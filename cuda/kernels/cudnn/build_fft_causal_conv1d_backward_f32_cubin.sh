#!/bin/sh
set -eu
if [ "$#" -lt 2 ] || [ "$#" -gt 4 ]; then
    echo "usage: $0 <ptxjit> <libnvJitLink.so.12> [output.cubin [input.ptx]]" >&2
    exit 2
fi
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
PTXJIT=$1
NVJITLINK=$2
OUTPUT=${3:-"$SCRIPT_DIR/fft_causal_conv1d_backward_f32.sm_86.cubin"}
PTX_INPUT=${4:-"$SCRIPT_DIR/fft_causal_conv1d_backward_f32.ptx"}
"$PTXJIT" "$NVJITLINK" "$PTX_INPUT" "$OUTPUT"
python3 "$SCRIPT_DIR/verify_fft_causal_conv1d_backward_f32_cubin.py" \
    --ptx "$PTX_INPUT" --cubin "$OUTPUT"
shasum -a 256 "$OUTPUT"
