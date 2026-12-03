#!/bin/sh
set -eu

if [ "$#" -lt 2 ]; then
  echo "Usage: $0 <source.cu> <output.ptx> [extra clang arguments...]" >&2
  exit 64
fi

source=$1
output=$2
shift 2

if [ ! -f "$source" ]; then
  echo "CUDA source not found: $source" >&2
  exit 66
fi

CLANG=${CLANG:-clang}
LLC=${LLC:-llc}
if ! command -v "$CLANG" >/dev/null 2>&1; then
  echo "Clang not found; set CLANG to an LLVM clang executable" >&2
  exit 127
fi
if ! command -v "$LLC" >/dev/null 2>&1; then
  echo "llc not found; set LLC to an LLVM llc executable with NVPTX support" >&2
  exit 127
fi

tmp_root=${TMPDIR:-/tmp}
work_dir=$(mktemp -d "${tmp_root%/}/cuda-sm86.XXXXXX")
trap 'rm -rf "$work_dir"' EXIT HUP INT TERM
mkdir -p "$(dirname "$output")"

echo "Clang: $CLANG"
"$CLANG" --version | sed -n '1,2p'
echo "llc: $LLC"
"$LLC" --version | sed -n '1,3p'
echo "Compiling CUDA device source for sm_86 to LLVM IR: $source"

# This small-header path uses Clang's CUDA builtins. It does not provide CUDA
# runtime headers, libdevice, host compilation, ptxas, or cubin generation.
"$CLANG" \
  --cuda-device-only \
  --cuda-gpu-arch=sm_86 \
  -nocudainc \
  -nocudalib \
  '-D__global__=__attribute__((global))' \
  -include __clang_cuda_builtin_vars.h \
  "$@" \
  -O2 \
  -S \
  -emit-llvm \
  "$source" \
  -o "$work_dir/device.ll"

echo "Lowering LLVM IR to NVPTX sm_86: $output"
"$LLC" \
  -march=nvptx64 \
  -mcpu=sm_86 \
  -mattr="+ptx${NVPTX_ISA:-70}" \
  -O=2 \
  -o "$output" \
  "$work_dir/device.ll"

if ! grep -Fqx '.target sm_86' "$output"; then
  echo "Generated PTX does not target sm_86: $output" >&2
  exit 1
fi
if ! grep -Eq '^[[:space:]]*\.visible[[:space:]]+\.entry[[:space:]]+' "$output"; then
  echo "Generated PTX has no visible kernel entry: $output" >&2
  exit 1
fi

echo "PTX generated successfully: $output"
if command -v shasum >/dev/null 2>&1; then
  shasum -a 256 "$output"
elif command -v sha256sum >/dev/null 2>&1; then
  sha256sum "$output"
fi
