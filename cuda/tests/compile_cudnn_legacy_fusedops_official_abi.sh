#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd)
OFFICIAL_CUDNN_INCLUDE=${1:-${CUDNN_9281_INCLUDE:-}}
CUDA_INCLUDE=${2:-${CUDA_INCLUDE_DIR:-"$REPO_ROOT/include"}}
TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cudnn-fusedops-official-abi.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT INT TERM

if [ -z "$OFFICIAL_CUDNN_INCLUDE" ] ||
   [ ! -f "$OFFICIAL_CUDNN_INCLUDE/cudnn.h" ]; then
  echo "usage: $0 <official-cudnn-9.28.1-include> [cuda-toolkit-include]" >&2
  exit 2
fi
if [ ! -f "$CUDA_INCLUDE/cuda_runtime_api.h" ]; then
  echo "missing CUDA Toolkit cuda_runtime_api.h in $CUDA_INCLUDE" >&2
  exit 2
fi

CC=${CC:-cc}
"$CC" -std=c11 -Wall -Wextra -Werror -Wno-deprecated-declarations \
  -I "$OFFICIAL_CUDNN_INCLUDE" -I "$CUDA_INCLUDE" \
  -c "$SCRIPT_DIR/cudnn_legacy_fusedops_official_abi.c" \
  -o "$TEMP_DIR/fusedops-official-abi.o"
echo "cuDNN 9.28.1 FusedOps official-header ABI fixture passed"
