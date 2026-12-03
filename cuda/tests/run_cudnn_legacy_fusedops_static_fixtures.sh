#!/bin/sh
set -eu

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
  echo "usage: $0 <official-cudnn-9.28.1-include> [cuda-runtime-include]" >&2
  exit 2
fi

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
CUDA_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd -P)
OFFICIAL_CUDNN_INCLUDE=$1
CUDA_INCLUDE_DIR=${2:-${CUDA_INCLUDE_DIR:-"$CUDA_DIR/include"}}
CC=${CC:-clang}
TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cudnn-fusedops-static.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM

"$SCRIPT_DIR/compile_cudnn_legacy_fusedops_official_abi.sh" \
  "$OFFICIAL_CUDNN_INCLUDE" "$CUDA_INCLUDE_DIR"

"$CC" -std=c11 -Wall -Wextra -Werror -fsyntax-only \
  -I "$CUDA_DIR/include" -I "$CUDA_DIR" -I "$CUDA_DIR/kernels/cudnn" \
  "$CUDA_DIR/cudnn_legacy_fusedops.c"

"$CC" -std=c11 -Wall -Wextra -Werror -Wno-deprecated-declarations \
  -fsyntax-only -I "$OFFICIAL_CUDNN_INCLUDE" -I "$CUDA_INCLUDE_DIR" \
  "$SCRIPT_DIR/cudnn_legacy_fusedops_bn_finalize_gpu.c"

"$CC" -std=c11 -Wall -Wextra -Werror -O2 \
  "$SCRIPT_DIR/cudnn_legacy_fusedops_bn_finalize_oracle.c" -lm \
  -o "$TEMP_DIR/cudnn_legacy_fusedops_bn_finalize_oracle"
"$TEMP_DIR/cudnn_legacy_fusedops_bn_finalize_oracle"

echo "cuDNN FusedOps BN finalize official ABI, host source, GPU fixture compile and CPU fixtures passed"
