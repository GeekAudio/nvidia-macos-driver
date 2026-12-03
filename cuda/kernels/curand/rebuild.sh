#!/bin/sh
set -eu

if [ "$#" -lt 2 ] || [ "$#" -gt 4 ]; then
  echo "usage: $0 <ptxjit> <libnvJitLink.so.12> [output.cubin [output.ptx]]" >&2
  exit 2
fi

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
PTXJIT=$1
NVJITLINK=$2
OUTPUT=${3:-"$SCRIPT_DIR/curand_philox.sm_86.cubin"}
PTX_OUTPUT=${4:-"${OUTPUT%.cubin}.ptx"}
REPO_CUDA=$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd -P)

"$REPO_CUDA/kernels/compile-cu-sm86-ptx.sh" \
  "$SCRIPT_DIR/curand_philox.cu" "$PTX_OUTPUT"
"$PTXJIT" "$NVJITLINK" "$PTX_OUTPUT" "$OUTPUT"

MAGIC=$(od -An -N6 -tx1 "$OUTPUT" | tr -d ' \n')
MACHINE=$(od -An -j18 -N2 -tx1 "$OUTPUT" | tr -d ' \n')
ABI_VERSION=$(od -An -j8 -N1 -tx1 "$OUTPUT" | tr -d ' \n')
SM_FLAG=$(od -An -j48 -N1 -tx1 "$OUTPUT" | tr -d ' \n')
[ "$MAGIC" = "7f454c460201" ] || { echo "output is not an ELF64 cubin" >&2; exit 1; }
[ "$MACHINE" = "be00" ] || { echo "output is not an NVIDIA CUDA cubin" >&2; exit 1; }
[ "$ABI_VERSION" = "07" ] || { echo "unexpected ELF ABI version: $ABI_VERSION" >&2; exit 1; }
[ "$SM_FLAG" = "56" ] || { echo "output is not an sm_86 cubin" >&2; exit 1; }
python3 "$REPO_CUDA/kernels/cublaslt/verify_cubin.py" \
  --entry nvk_curand_philox_generate --parameter-size 40 \
  --ptx "$PTX_OUTPUT" --cubin "$OUTPUT"
shasum -a 256 "$OUTPUT" "$PTX_OUTPUT"
