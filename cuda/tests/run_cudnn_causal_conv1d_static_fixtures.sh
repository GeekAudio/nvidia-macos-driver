#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
CUDA_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd -P)
CC=${CC:-clang}
TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cudnn-causal-conv1d.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM

"$CC" -std=c11 -Wall -Wextra -Werror -fsyntax-only \
    -I "$CUDA_DIR/include" -I "$CUDA_DIR" \
    "$CUDA_DIR/cudnn_subquadratic_ops.c"
"$CC" -std=c11 -Wall -Wextra -Werror -fsyntax-only \
    -I "$CUDA_DIR/include" -I "$CUDA_DIR" \
    "$SCRIPT_DIR/cudnn_causal_conv1d_official_abi.c"

"$CC" -std=c11 -O2 -Wall -Wextra -Werror \
    "$SCRIPT_DIR/cudnn_causal_conv1d_cpu_oracle.c" -lm \
    -o "$TEMP_DIR/cpu-oracle"
"$TEMP_DIR/cpu-oracle"

"$CC" -std=c11 -O2 -Wall -Wextra -Werror -ffunction-sections \
    -fdata-sections -I "$CUDA_DIR/include" -I "$CUDA_DIR" \
    "$CUDA_DIR/cudnn_subquadratic_ops.c" \
    "$SCRIPT_DIR/cudnn_causal_conv1d_version_test.c" \
    -Wl,-dead_strip -pthread -o "$TEMP_DIR/version-check"
"$TEMP_DIR/version-check"
