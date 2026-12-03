#!/bin/sh
set -eu

if [ "$#" -ne 1 ]; then
  echo "usage: $0 <cudnn-9.28.1-include-directory>" >&2
  exit 2
fi

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
CUDA_INCLUDE=${CUDA_INCLUDE:-"$SCRIPT_DIR/../include"}
CC=${CC:-clang}
"$CC" -std=c11 -Wall -Wextra -Werror -Wno-deprecated-declarations \
  -I "$1" -I "$CUDA_INCLUDE" -fsyntax-only \
  "$SCRIPT_DIR/cudnn_divnorm_official_abi.c"
echo "cuDNN 9.28.1 DivisiveNormalization official-header ABI fixture passed"
