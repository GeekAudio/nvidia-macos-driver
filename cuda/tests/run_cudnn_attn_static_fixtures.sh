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
  "$CUDA_DIR/cudnn_attn.c" "$CUDA_DIR/cudnn_seq_data.c" \
  "$SCRIPT_DIR/cudnn_attn_fake_driver.c" \
  "$TMP_DIR/cudnn-attn-official-abi.o" \
  -o "$TMP_DIR/cudnn-attn-fixture"
"$TMP_DIR/cudnn-attn-fixture"

"${CC:-cc}" -std=c11 -Wall -Wextra -Werror -pthread \
  -I"$CUDA_DIR/include" -I"$CUDA_DIR" \
  "$CUDA_DIR/cudnn_attn.c" "$CUDA_DIR/cudnn_seq_data.c" \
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
