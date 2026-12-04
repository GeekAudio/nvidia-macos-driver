#!/bin/sh
set -eu

if [ "$#" -gt 3 ]; then
  echo "usage: $0 [official-cudnn-include [cuda-runtime-include [cuda-crt-include]]]" >&2
  exit 2
fi

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
CUDA_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd -P)
OFFICIAL_CUDNN_INCLUDE=${1:-${CUDNN_9281_INCLUDE:-}}
CUDA_INCLUDE=${2:-${CUDA_INCLUDE_DIR:-"$CUDA_DIR/include"}}
CUDA_CRT_INCLUDE=${3:-${CUDA_CRT_INCLUDE_DIR:-}}
TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cudnn-bn-inference.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM
CC=${CC:-cc}

if [ -n "$OFFICIAL_CUDNN_INCLUDE" ]; then
  if [ ! -f "$OFFICIAL_CUDNN_INCLUDE/cudnn.h" ]; then
    echo "official cuDNN include directory does not contain cudnn.h" >&2
    exit 2
  fi
  if [ -n "$CUDA_CRT_INCLUDE" ]; then
    "$CC" -std=c11 -Wall -Wextra -Werror -Wno-deprecated-declarations \
      -DNVK_BN_ABI_REQUIRE_OFFICIAL_VERSION=1 \
      -I "$OFFICIAL_CUDNN_INCLUDE" -I "$CUDA_INCLUDE" -I "$CUDA_CRT_INCLUDE" \
      -c "$SCRIPT_DIR/cudnn_batchnorm_inference_official_abi.c" \
      -o "$TEMP_DIR/batchnorm-inference-official-abi.o"
  else
    "$CC" -std=c11 -Wall -Wextra -Werror -Wno-deprecated-declarations \
      -DNVK_BN_ABI_REQUIRE_OFFICIAL_VERSION=1 \
      -I "$OFFICIAL_CUDNN_INCLUDE" -I "$CUDA_INCLUDE" \
      -c "$SCRIPT_DIR/cudnn_batchnorm_inference_official_abi.c" \
      -o "$TEMP_DIR/batchnorm-inference-official-abi.o"
  fi
else
  echo "official-header ABI fixture skipped: set CUDNN_9281_INCLUDE or pass its directory" >&2
fi

"$CC" -std=c11 -Wall -Wextra -Werror -Wno-deprecated-declarations \
  -I "$CUDA_DIR/include" \
  -c "$SCRIPT_DIR/cudnn_batchnorm_inference_official_abi.c" \
  -o "$TEMP_DIR/batchnorm-inference-local-abi.o"

"$CC" -std=c11 -O2 -Wall -Wextra -Werror \
  -I "$CUDA_DIR/include" -I "$SCRIPT_DIR" \
  "$SCRIPT_DIR/cudnn_batchnorm_inference_mixed_oracle_test.c" -lm \
  -o "$TEMP_DIR/batchnorm-inference-oracle"
"$TEMP_DIR/batchnorm-inference-oracle"
echo "cuDNN BatchNorm inference ABI and CPU oracle fixtures passed"
