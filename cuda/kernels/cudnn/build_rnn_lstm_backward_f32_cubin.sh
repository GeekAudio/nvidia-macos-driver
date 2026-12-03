#!/bin/sh
set -eu

if [ "$#" -lt 2 ] || [ "$#" -gt 4 ]; then
    echo "usage: $0 <ptxjit> <libnvJitLink.so.12> [output.cubin [input.ptx]]" >&2
    exit 2
fi

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
PTXJIT=$1
NVJITLINK=$2
OUTPUT=${3:-"$SCRIPT_DIR/rnn_lstm_backward_f32.sm_86.cubin"}
PTX_INPUT=${4:-"$SCRIPT_DIR/rnn_lstm_backward_f32.ptx"}

DYLD_LIBRARY_PATH= "$PTXJIT" "$NVJITLINK" "$PTX_INPUT" "$OUTPUT"
python3 "$SCRIPT_DIR/../cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_rnn_lstm_backward_init_f32_v1 --parameter-size 56 \
    --ptx "$PTX_INPUT" --cubin "$OUTPUT"
python3 "$SCRIPT_DIR/../cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_rnn_lstm_backward_gate_f32_v1 --parameter-size 88 \
    --ptx "$PTX_INPUT" --cubin "$OUTPUT"
python3 "$SCRIPT_DIR/../cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_rnn_lstm_backward_recurrent_f32_v1 --parameter-size 64 \
    --ptx "$PTX_INPUT" --cubin "$OUTPUT"
python3 "$SCRIPT_DIR/../cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_rnn_lstm_backward_input_f32_v1 --parameter-size 56 \
    --ptx "$PTX_INPUT" --cubin "$OUTPUT"
python3 "$SCRIPT_DIR/../cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_rnn_lstm_backward_finish_f32_v1 --parameter-size 72 \
    --ptx "$PTX_INPUT" --cubin "$OUTPUT"
python3 "$SCRIPT_DIR/../cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_rnn_lstm_backward_wgrad_f32_v1 --parameter-size 88 \
    --ptx "$PTX_INPUT" --cubin "$OUTPUT"
shasum -a 256 "$OUTPUT"
