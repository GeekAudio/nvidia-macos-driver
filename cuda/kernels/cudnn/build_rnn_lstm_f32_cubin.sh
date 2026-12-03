#!/bin/sh
set -eu

if [ "$#" -lt 2 ] || [ "$#" -gt 4 ]; then
    echo "usage: $0 <ptxjit> <libnvJitLink.so.12> [output.cubin [input.ptx]]" >&2
    exit 2
fi

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
PTXJIT=$1
NVJITLINK=$2
OUTPUT=${3:-"$SCRIPT_DIR/rnn_lstm_f32.sm_86.cubin"}
PTX_INPUT=${4:-"$SCRIPT_DIR/rnn_lstm_f32.ptx"}

DYLD_LIBRARY_PATH= "$PTXJIT" "$NVJITLINK" "$PTX_INPUT" "$OUTPUT"
python3 "$SCRIPT_DIR/../cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_rnn_lstm_init_f32_v1 --parameter-size 80 \
    --ptx "$PTX_INPUT" --cubin "$OUTPUT"
python3 "$SCRIPT_DIR/../cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_rnn_lstm_step_f32_v2 --parameter-size 128 \
    --ptx "$PTX_INPUT" --cubin "$OUTPUT"
python3 "$SCRIPT_DIR/../cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_rnn_lstm_init_reserve_f32_v1 --parameter-size 72 \
    --ptx "$PTX_INPUT" --cubin "$OUTPUT"
shasum -a 256 "$OUTPUT"
