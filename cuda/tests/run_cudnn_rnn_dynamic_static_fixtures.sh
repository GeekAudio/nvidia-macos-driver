#!/bin/sh
set -eu

if [ "$#" -gt 3 ]; then
    echo "usage: $0 [official-cudnn-include-dir [cuda-runtime-include-dir [cuda-crt-include-dir]]]" >&2
    exit 2
fi

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
CUDA_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd -P)
OFFICIAL_CUDNN_INCLUDE=${1:-"$CUDA_DIR/build/official-headers/cudnn/include"}
CUDA_RUNTIME_INCLUDE=${2:-"$CUDA_DIR/build/official-headers/nvidia-cuda-runtime-cu12-12.9.79/nvidia/cuda_runtime/include"}
CUDA_CRT_INCLUDE=${3:-"$CUDA_DIR/build/official-headers/nvidia-cuda-nvcc-cu12-12.9.86/nvidia/cuda_nvcc/include"}
CC=${CC:-clang}
TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cudnn-rnn-dynamic-fixtures.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM

"$CC" -std=c11 -fsyntax-only -Wall -Wextra -Werror \
    -DNVK_RNN_ABI_REQUIRE_OFFICIAL_VERSION=1 \
    -I "$OFFICIAL_CUDNN_INCLUDE" -I "$CUDA_RUNTIME_INCLUDE" \
    -I "$CUDA_CRT_INCLUDE" "$SCRIPT_DIR/cudnn_rnn_dynamic_f32_official_abi.c"
"$CC" -std=c11 -fsyntax-only -Wall -Wextra -Werror \
    -I "$CUDA_DIR/include" "$SCRIPT_DIR/cudnn_rnn_dynamic_f32_official_abi.c"
"$CC" -std=c11 -fsyntax-only -Wall -Wextra -Werror \
    -I "$CUDA_DIR/include" -I "$CUDA_DIR" \
    "$CUDA_DIR/cudnn_rnn_execute.c"

echo "RNN dynamic official ABI and host-source fixtures passed"
