#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
REPO_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd -P)
if [ "$#" -ne 2 ]; then
    echo "usage: $0 <official-cudnn-include> <official-cuda-toolkit-include>" >&2
    exit 2
fi
OFFICIAL_INCLUDE=$1
CUDA_INCLUDE=$2
CC=${CC:-clang}
BUILD_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cudnn-gat-bwd-static.XXXXXX")
trap 'rm -rf "$BUILD_DIR"' EXIT HUP INT TERM
cd "$REPO_ROOT"

"$CC" -std=c11 -O2 -Wall -Wextra -Werror -I "$REPO_ROOT/cuda/include" \
    -I "$SCRIPT_DIR" \
    "$SCRIPT_DIR/cudnn_gnn_mha_gat_oracle.c" \
    "$SCRIPT_DIR/cudnn_gnn_mha_gat_backward_oracle.c" \
    "$SCRIPT_DIR/cudnn_gnn_mha_gat_backward_oracle_test.c" -lm \
    -o "$BUILD_DIR/cudnn_gat_bwd_oracle_test"
"$BUILD_DIR/cudnn_gat_bwd_oracle_test"

"$CC" -std=c11 -Wall -Wextra -Werror -I "$REPO_ROOT/cuda/include" \
    -I "$REPO_ROOT/cuda" -c \
    "$REPO_ROOT/cuda/cudnn_gnn_mha_gat_backward.c" \
    -o "$BUILD_DIR/cudnn_gat_bwd_host.o"
"$CC" -std=c11 -Wall -Wextra -Werror -I "$REPO_ROOT/cuda/include" \
    -I "$REPO_ROOT/cuda/kernels/cudnn" -c \
    "$SCRIPT_DIR/cudnn_gnn_mha_gat_backward_local_abi.c" \
    -o "$BUILD_DIR/cudnn_gat_bwd_local_abi.o"
"$CC" -std=c11 -Wall -Wextra -Werror -I "$OFFICIAL_INCLUDE" \
    -I "$CUDA_INCLUDE" -c \
    "$SCRIPT_DIR/cudnn_gnn_mha_gat_backward_official_abi.c" \
    -o "$BUILD_DIR/cudnn_gat_bwd_official_abi.o"
"$CC" -std=c11 -Wall -Wextra -Werror -DNVK_TEST_OFFICIAL_HEADERS \
    -I "$OFFICIAL_INCLUDE" -I "$CUDA_INCLUDE" -c \
    "$SCRIPT_DIR/cudnn_gnn_mha_gat_backward_cuda.c" \
    -o "$BUILD_DIR/cudnn_gat_bwd_gpu_fixture.o"

"$REPO_ROOT/cuda/kernels/cudnn/build_gnn_mha_gat_backward_f32_ptx.sh" \
    "$REPO_ROOT/cuda/kernels/cudnn/gnn_mha_gat_backward_f32.cu" \
    "$BUILD_DIR/gat-backward.ptx"
echo "cuDNN GNN MHA GAT backward CPU, ABI, PTX, and GPU-fixture compile checks passed; GPU fixture was not run"
