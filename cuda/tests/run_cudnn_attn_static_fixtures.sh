#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
CUDA_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
OFFICIAL_INCLUDE=${CUDNN_OFFICIAL_INCLUDE:-"$CUDA_DIR/build/official-headers/cudnn/include"}
TMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cudnn-attn.XXXXXX")
trap 'rm -rf "$TMP_DIR"' EXIT HUP INT TERM

touch "$TMP_DIR/fake.cubin"

"${CC:-cc}" -std=c11 -Wall -Wextra -Werror -pthread \
  -I"$OFFICIAL_INCLUDE" \
  -I"$CUDA_DIR/include" \
  -c "$SCRIPT_DIR/cudnn_attn_official_abi.c" \
  -o "$TMP_DIR/cudnn-attn-official-abi.o"
"${CC:-cc}" -std=c11 -Wall -Wextra -Werror -pthread \
  -I"$CUDA_DIR/include" -I"$CUDA_DIR" \
  "$CUDA_DIR/cudnn_attn.c" "$CUDA_DIR/cudnn_attn_training.c" \
  "$CUDA_DIR/cudnn_seq_data.c" \
  "$SCRIPT_DIR/cudnn_attn_fake_driver.c" \
  "$TMP_DIR/cudnn-attn-official-abi.o" \
  -o "$TMP_DIR/cudnn-attn-fixture"
"$TMP_DIR/cudnn-attn-fixture"

"${CC:-cc}" -std=c11 -Wall -Wextra -Werror -pthread \
  -I"$CUDA_DIR/include" -I"$CUDA_DIR" \
  "$CUDA_DIR/cudnn_attn.c" "$CUDA_DIR/cudnn_attn_training.c" \
  "$CUDA_DIR/cudnn_seq_data.c" \
  "$SCRIPT_DIR/cudnn_attn_fake_driver.c" \
  "$SCRIPT_DIR/cudnn_attn_dispatch_test.c" \
  -o "$TMP_DIR/cudnn-attn-dispatch"
NVK_CUDNN_ATTN_F32_CUBIN="$TMP_DIR/fake.cubin" \
  "$TMP_DIR/cudnn-attn-dispatch" "$TMP_DIR/fake.cubin"

"${CC:-cc}" -std=c11 -Wall -Wextra -Werror \
  "$SCRIPT_DIR/cudnn_attn_f32_oracle.c" \
  "$SCRIPT_DIR/cudnn_attn_f32_oracle_test.c" -lm \
  -o "$TMP_DIR/cudnn-attn-oracle"
"$TMP_DIR/cudnn-attn-oracle"

"${CC:-cc}" -std=c11 -Wall -Wextra -Werror -I"$SCRIPT_DIR" \
  "$SCRIPT_DIR/cudnn_mha_training_f32_oracle.c" \
  "$SCRIPT_DIR/cudnn_mha_training_f32_oracle_test.c" -lm \
  -o "$TMP_DIR/cudnn-mha-training-oracle"
"$TMP_DIR/cudnn-mha-training-oracle"

VERIFY_CUBIN="$CUDA_DIR/kernels/cudnn/../cublaslt/verify_cubin.py"
MHA_TRAINING_PTX="$TMP_DIR/mha_training_f32.ptx"
"$CUDA_DIR/kernels/cudnn/build_mha_training_f32_ptx.sh" \
  "$CUDA_DIR/kernels/cudnn/mha_training_f32.cu" "$MHA_TRAINING_PTX"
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
  python3 "$VERIFY_CUBIN" --entry "$entry" --parameter-size 320 \
    --ptx "$MHA_TRAINING_PTX" \
    --cubin "$CUDA_DIR/kernels/cudnn/mha_training_f32.sm_86.cubin"
done
