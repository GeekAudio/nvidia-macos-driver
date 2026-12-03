#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
REPO_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd -P)
if [ "$#" -ne 2 ]; then
    echo "usage: $0 <official-cuDNN-include> <CUDA-Toolkit-include>" >&2
    exit 2
fi
OFFICIAL_INCLUDE=$1
CUDA_TOOLKIT_INCLUDE=$2
CLANG=${CC:-clang}
BUILD_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cudnn-gat-v2-bwd-static.XXXXXX")
trap 'rm -rf "$BUILD_DIR"' EXIT HUP INT TERM
cd "$REPO_ROOT"

"$CLANG" -std=c11 -O2 -Wall -Wextra -Werror -I "$REPO_ROOT/cuda/include" \
    -I "$SCRIPT_DIR" \
    "$SCRIPT_DIR/cudnn_gnn_mha_gat_v2_oracle.c" \
    "$SCRIPT_DIR/cudnn_gnn_mha_gat_v2_backward_oracle.c" \
    "$SCRIPT_DIR/cudnn_gnn_mha_gat_v2_backward_oracle_test.c" -lm \
    -o "$BUILD_DIR/cudnn_gat_v2_bwd_oracle_test"
"$BUILD_DIR/cudnn_gat_v2_bwd_oracle_test"

"$CLANG" -std=c11 -Wall -Wextra -Werror -I "$REPO_ROOT/cuda/include" \
    -I "$REPO_ROOT/cuda" -c \
    "$REPO_ROOT/cuda/cudnn_gnn_mha_gat_v2_backward.c" \
    -o "$BUILD_DIR/cudnn_gat_v2_bwd_host.o"
"$CLANG" -std=c11 -Wall -Wextra -Werror -I "$REPO_ROOT/cuda/include" \
    -I "$REPO_ROOT/cuda/kernels/cudnn" -c \
    "$SCRIPT_DIR/cudnn_gnn_mha_gat_v2_backward_local_abi.c" \
    -o "$BUILD_DIR/cudnn_gat_v2_bwd_local_abi.o"
"$CLANG" -std=c11 -Wall -Wextra -Werror -I "$OFFICIAL_INCLUDE" \
    -I "$CUDA_TOOLKIT_INCLUDE" -c \
    "$SCRIPT_DIR/cudnn_gnn_mha_gat_v2_backward_official_abi.c" \
    -o "$BUILD_DIR/cudnn_gat_v2_bwd_official_abi.o"
"$CLANG" -std=c11 -Wall -Wextra -Werror -DNVK_TEST_OFFICIAL_HEADERS \
    -I "$OFFICIAL_INCLUDE" -I "$CUDA_TOOLKIT_INCLUDE" -c \
    "$SCRIPT_DIR/cudnn_gnn_mha_gat_v2_backward_cuda.c" \
    -o "$BUILD_DIR/cudnn_gat_v2_bwd_gpu_fixture.o"

fixture="$REPO_ROOT/cuda/kernels/cudnn/gnn_mha_gat_v2_backward_f32"
for stage in zero scores features reduce_source reduce_weights; do
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "nvk_cudnn_gnn_mha_gat_v2_backward_${stage}_f32_v1" \
        --parameter-size 248 --ptx "$fixture.ptx" --cubin "$fixture.sm_86.cubin"
done
echo "cuDNN GNN MHA GATv2 backward CPU, ABI, PTX, cubin, and GPU-fixture compile checks passed; no GPU was accessed"
