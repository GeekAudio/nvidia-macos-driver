#!/bin/sh
set -eu

if [ "$#" -lt 2 ] || [ "$#" -gt 4 ]; then
    echo "usage: $0 <ptxjit> <libnvJitLink.so.12> [output.cubin [input.ptx]]" >&2
    exit 2
fi

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
PTXJIT=$1
NVJITLINK=$2
OUTPUT=${3:-"$SCRIPT_DIR/gnn_agg_simple_f32.sm_86.cubin"}
PTX_INPUT=${4:-"$SCRIPT_DIR/gnn_agg_simple_f32.ptx"}
VERIFY="$SCRIPT_DIR/../cublaslt/verify_cubin.py"

# ptxjit loads Linux nvJitLink through its ELF loader. Keep caller LLVM paths
# from shadowing macOS dependencies of ptxjit.
DYLD_LIBRARY_PATH= "$PTXJIT" "$NVJITLINK" "$PTX_INPUT" "$OUTPUT"
python3 "$VERIFY" \
    --entry nvk_cudnn_gnn_agg_simple_forward_f32_v1 --parameter-size 136 \
    --ptx "$PTX_INPUT" --cubin "$OUTPUT"
python3 "$VERIFY" \
    --entry nvk_cudnn_gnn_agg_simple_backward_f32_v1 --parameter-size 136 \
    --ptx "$PTX_INPUT" --cubin "$OUTPUT"
shasum -a 256 "$OUTPUT"
