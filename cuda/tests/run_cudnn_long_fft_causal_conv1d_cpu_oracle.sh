#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
CC=${CC:-clang}
TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cudnn-longfft-oracle.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM

"$CC" -std=c11 -O2 -Wall -Wextra -Werror \
    "$SCRIPT_DIR/cudnn_long_fft_causal_conv1d_cpu_oracle.c" -lm \
    -o "$TEMP_DIR/cudnn_long_fft_causal_conv1d_cpu_oracle"
"$TEMP_DIR/cudnn_long_fft_causal_conv1d_cpu_oracle"
