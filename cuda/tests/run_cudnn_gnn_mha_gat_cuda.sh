#!/bin/sh
set -eu

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
    echo "usage: $0 <local-sdk-root> [gnn_mha_gat_f32.sm_86.cubin]" >&2
    exit 2
fi

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
SDK_ROOT=$1
CUBIN=${2:-"$SDK_ROOT/cuda/kernels/cudnn/gnn_mha_gat_f32.sm_86.cubin"}
CLANG=${CLANG:-clang}
BUILD_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cudnn-gat-gpu.XXXXXX")
trap 'rm -rf "$BUILD_DIR"' EXIT HUP INT TERM

if [ ! -f "$SDK_ROOT/bin/libcudnn.dylib" ] ||
   [ ! -f "$SDK_ROOT/bin/libcudart.dylib" ] ||
   [ ! -f "$CUBIN" ]; then
    echo "missing SDK cuDNN/runtime library or sm_86 cubin" >&2
    exit 1
fi

"$CLANG" -std=c11 -O2 -Wall -Wextra -Werror \
    -I "$SDK_ROOT/include" \
    -I "$SCRIPT_DIR" \
    "$SCRIPT_DIR/cudnn_gnn_mha_gat_cuda.c" \
    "$SCRIPT_DIR/cudnn_gnn_mha_gat_oracle.c" \
    "$SDK_ROOT/bin/libcudnn.dylib" "$SDK_ROOT/bin/libcudart.dylib" \
    -Wl,-rpath,"$SDK_ROOT/bin" -pthread \
    -o "$BUILD_DIR/cudnn_gnn_mha_gat_cuda"

NVK_CUDNN_GNN_MHA_GAT_CUBIN="$CUBIN" \
DYLD_LIBRARY_PATH="$SDK_ROOT/bin${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}" \
    "$BUILD_DIR/cudnn_gnn_mha_gat_cuda"
