#!/bin/sh
set -eu

if [ "$#" -lt 2 ] || [ "$#" -gt 4 ]; then
    echo "usage: $0 <ptxjit> <libnvJitLink.so.12> [output.cubin [input.ptx]]" >&2
    exit 2
fi

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
PTXJIT=$1
NVJITLINK=$2
OUTPUT=${3:-"$SCRIPT_DIR/spatial_transformer_f32.sm_86.cubin"}
PTX_INPUT=${4:-"$SCRIPT_DIR/spatial_transformer_f32.ptx"}
VERIFY="$SCRIPT_DIR/../cublaslt/verify_cubin.py"

"$PTXJIT" "$NVJITLINK" "$PTX_INPUT" "$OUTPUT"
python3 "$VERIFY" \
    --entry nvk_cudnn_st_grid_forward_f32_v1 --parameter-size 32 \
    --ptx "$PTX_INPUT" --cubin "$OUTPUT"
python3 "$VERIFY" \
    --entry nvk_cudnn_st_grid_backward_f32_v1 --parameter-size 32 \
    --ptx "$PTX_INPUT" --cubin "$OUTPUT"
python3 "$VERIFY" \
    --entry nvk_cudnn_st_sampler_forward_f32_v1 --parameter-size 80 \
    --ptx "$PTX_INPUT" --cubin "$OUTPUT"
python3 "$VERIFY" \
    --entry nvk_cudnn_st_sampler_forward_f16_v1 --parameter-size 80 \
    --ptx "$PTX_INPUT" --cubin "$OUTPUT"
python3 "$VERIFY" \
    --entry nvk_cudnn_st_sampler_forward_bf16_v1 --parameter-size 80 \
    --ptx "$PTX_INPUT" --cubin "$OUTPUT"
python3 "$VERIFY" \
    --entry nvk_cudnn_st_sampler_backward_init_f32_v1 --parameter-size 120 \
    --ptx "$PTX_INPUT" --cubin "$OUTPUT"
python3 "$VERIFY" \
    --entry nvk_cudnn_st_sampler_backward_f32_v1 --parameter-size 120 \
    --ptx "$PTX_INPUT" --cubin "$OUTPUT"
python3 "$VERIFY" \
    --entry nvk_cudnn_st_sampler_backward_f16_v1 --parameter-size 120 \
    --ptx "$PTX_INPUT" --cubin "$OUTPUT"
python3 "$VERIFY" \
    --entry nvk_cudnn_st_sampler_backward_bf16_v1 --parameter-size 120 \
    --ptx "$PTX_INPUT" --cubin "$OUTPUT"
python3 "$VERIFY" \
    --entry nvk_cudnn_st_sampler_backward_dx_f16_v1 --parameter-size 120 \
    --ptx "$PTX_INPUT" --cubin "$OUTPUT"
python3 "$VERIFY" \
    --entry nvk_cudnn_st_sampler_backward_dx_bf16_v1 --parameter-size 120 \
    --ptx "$PTX_INPUT" --cubin "$OUTPUT"
shasum -a 256 "$OUTPUT"
