#!/bin/sh
set -eu

if [ "$#" -lt 2 ] || [ "$#" -gt 3 ]; then
    echo "usage: $0 <official-cudnn-include-dir> <cuda-runtime-include-dir> [cuda-crt-include-dir]" >&2
    exit 2
fi

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
CUDA_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd -P)
OFFICIAL_CUDNN_INCLUDE=$1
CUDA_RUNTIME_INCLUDE=$2
CUDA_CRT_INCLUDE=${3:-"$CUDA_RUNTIME_INCLUDE"}
CC=${CC:-clang}
TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cudnn-ctc-fixture.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM

# Compile the same signature assertions against NVIDIA's headers and the fork's.
"$CC" -std=c11 -fsyntax-only \
    -DNVK_CTC_ABI_REQUIRE_OFFICIAL_VERSION=1 \
    -I "$OFFICIAL_CUDNN_INCLUDE" -I "$CUDA_RUNTIME_INCLUDE" \
    -I "$CUDA_CRT_INCLUDE" \
    "$SCRIPT_DIR/cudnn_ctc_official_abi.c"
"$CC" -std=c11 -fsyntax-only -I "$CUDA_DIR/include" \
    "$SCRIPT_DIR/cudnn_ctc_official_abi.c"

# The oracle is independent of CUDA and validates CTC paths and gradients on CPU.
"$CC" -std=c11 -O2 -Wall -Wextra \
    "$SCRIPT_DIR/cudnn_ctc_cpu_oracle.c" -lm \
    -o "$TEMP_DIR/cudnn_ctc_cpu_oracle"
"$TEMP_DIR/cudnn_ctc_cpu_oracle"
echo "CTC official ABI fixtures passed against both header sets"
