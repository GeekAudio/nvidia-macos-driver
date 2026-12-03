#!/bin/sh
set -eu

if [ "$#" -ne 3 ]; then
    echo "usage: $0 <official-cudnn-include-dir> <official-cuda-runtime-include-dir> <official-cuda-nvcc-include-dir>" >&2
    exit 2
fi

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
CC=${CC:-clang}
"$CC" -std=c11 -O2 -Wall -Wextra -Werror \
    -I "$1" -I "$2" -I "$3" \
    "$SCRIPT_DIR/cudnn_longfft_causal_conv1d_official_abi.c" -fsyntax-only
