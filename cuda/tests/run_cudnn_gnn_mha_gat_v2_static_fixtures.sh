#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
REPO_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd -P)
OFFICIAL_INCLUDE=${CUDNN_9281_INCLUDE:-"$REPO_ROOT/cuda/build/official-headers/cudnn/include"}
CLANG=${CLANG:-clang}
BUILD_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cudnn-gat-v2-static.XXXXXX")
trap 'rm -rf "$BUILD_DIR"' EXIT HUP INT TERM

"$CLANG" -std=c11 -O2 -Wall -Wextra -Werror \
    -I "$REPO_ROOT/cuda/include" -I "$SCRIPT_DIR" \
    "$SCRIPT_DIR/cudnn_gnn_mha_gat_v2_oracle.c" \
    "$SCRIPT_DIR/cudnn_gnn_mha_gat_v2_oracle_test.c" -lm \
    -o "$BUILD_DIR/cudnn_gnn_mha_gat_v2_oracle_test"
"$BUILD_DIR/cudnn_gnn_mha_gat_v2_oracle_test"

"$CLANG" -std=c11 -Wall -Wextra -Werror \
    -I "$REPO_ROOT/cuda/include" -I "$REPO_ROOT/cuda" \
    -I "$REPO_ROOT/cuda/tests" -c \
    "$REPO_ROOT/cuda/cudnn_gnn_mha_gat_v2.c" \
    -o "$BUILD_DIR/cudnn_gnn_mha_gat_v2.o"
"$CLANG" -std=c11 -Wall -Wextra -Werror \
    -I "$REPO_ROOT/cuda/include" -I "$REPO_ROOT/cuda/tests" -c \
    "$SCRIPT_DIR/cudnn_gnn_mha_gat_v2_local_abi.c" \
    -o "$BUILD_DIR/cudnn_gnn_mha_gat_v2_local_abi.o"
"$CLANG" -std=c11 -Wall -Wextra -Werror -I "$OFFICIAL_INCLUDE" \
    -I "$REPO_ROOT/cuda/include" \
    -c "$SCRIPT_DIR/cudnn_gnn_mha_gat_v2_official_abi.c" \
    -o "$BUILD_DIR/cudnn_gnn_mha_gat_v2_official_abi.o"
"$CLANG" -std=c11 -Wall -Wextra -Werror \
    -I "$REPO_ROOT/cuda/include" -I "$SCRIPT_DIR" -c \
    "$SCRIPT_DIR/cudnn_gnn_mha_gat_v2_cuda.c" \
    -o "$BUILD_DIR/cudnn_gnn_mha_gat_v2_cuda.o"

echo "cuDNN GNN MHA GATv2 static fixtures compiled; GPU fixture was not run"
