#!/bin/sh
set -eu

if [ "$#" -lt 2 ] || [ "$#" -gt 4 ]; then
    echo "usage: $0 <ptxjit> <libnvJitLink.so.12> [output.cubin [input.ptx]]" >&2
    exit 2
fi

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
PTXJIT=$1
NVJITLINK=$2
OUTPUT=${3:-"$SCRIPT_DIR/mha_training_f32.sm_86.cubin"}
PTX_INPUT=${4:-"$SCRIPT_DIR/mha_training_f32.ptx"}
VERIFY="$SCRIPT_DIR/../cublaslt/verify_cubin.py"

DYLD_LIBRARY_PATH= "$PTXJIT" "$NVJITLINK" "$PTX_INPUT" "$OUTPUT"
for entry in \
    nvk_cudnn_mha_train_project_kv_v2 \
    nvk_cudnn_mha_train_forward_v2 \
    nvk_cudnn_mha_train_output_v2 \
    nvk_cudnn_mha_train_bwd_query_v2 \
    nvk_cudnn_mha_train_bwd_kv_v2 \
    nvk_cudnn_mha_train_bwd_reduce_q_v2 \
    nvk_cudnn_mha_train_bwd_reduce_k_v2 \
    nvk_cudnn_mha_train_bwd_reduce_v_v2 \
    nvk_cudnn_mha_train_bwd_weights_v2; do
    python3 "$VERIFY" --entry "$entry" --parameter-size 320 \
        --ptx "$PTX_INPUT" --cubin "$OUTPUT"
done
shasum -a 256 "$OUTPUT"
