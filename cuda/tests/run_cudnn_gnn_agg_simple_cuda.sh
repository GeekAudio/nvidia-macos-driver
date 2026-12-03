#!/bin/sh
set -eu

if [ "$#" -lt 1 ] || [ "$#" -gt 3 ]; then
    echo "usage: $0 <local-sdk-root> [libcudnn.dylib [sm_86.cubin]]" >&2
    exit 2
fi

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
REPO_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd -P)
SDK_ROOT=$1
CUDNN_LIB=${2:-"$SDK_ROOT/bin/libcudnn.dylib"}
CUBIN=${3:-"$REPO_ROOT/cuda/kernels/cudnn/gnn_agg_simple_f32.sm_86.cubin"}
CLANG=${CLANG:-clang}
BUILD_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cudnn-gnn-test.XXXXXX")
trap 'rm -rf "$BUILD_DIR"' EXIT HUP INT TERM

if [ ! -f "$CUDNN_LIB" ]; then
    echo "missing local cuDNN library: $CUDNN_LIB" >&2
    exit 1
fi
if [ ! -f "$CUBIN" ]; then
    echo "missing sm_86 cubin: $CUBIN" >&2
    exit 1
fi

"$CLANG" -std=c11 -O2 -Wall -Wextra -Werror \
    -I "$REPO_ROOT/cuda/include" -I "$SDK_ROOT/include" \
    "$SCRIPT_DIR/cudnn_gnn_agg_simple_cuda.c" \
    "$CUDNN_LIB" "$SDK_ROOT/bin/libcudart.dylib" \
    -Wl,-rpath,"$SDK_ROOT/bin" -o "$BUILD_DIR/cudnn_gnn_agg_simple_cuda"

NVK_CUDNN_GNN_AGG_SIMPLE_CUBIN="$CUBIN" \
DYLD_LIBRARY_PATH="$SDK_ROOT/bin${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}" \
    "$BUILD_DIR/cudnn_gnn_agg_simple_cuda"
