#!/bin/sh
set -eu
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-fft-causal-bwd-cpu.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM
CC=${CC:-clang}
"$CC" -std=c11 -O2 -Wall -Wextra \
    "$SCRIPT_DIR/cudnn_fft_causal_conv1d_backward_cpu_oracle.c" -lm \
    -o "$TEMP_DIR/cudnn_fft_causal_conv1d_backward_cpu_oracle"
"$TEMP_DIR/cudnn_fft_causal_conv1d_backward_cpu_oracle"
