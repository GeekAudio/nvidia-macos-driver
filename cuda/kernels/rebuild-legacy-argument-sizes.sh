#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: rebuild-legacy-argument-sizes.sh [output-directory]

Rebuild the legacy parameter-size test cubin and NVIDIA fatbin from the
checked-in PTX using nvJitLink and nvFatbin.

Required environment:
  NVJITLINK       path to compatible libnvJitLink.so.12
  NVFATBIN        path to NVIDIA libnvfatbin.so.12

Optional environment:
  PTXJIT           path to the SDK PTX-to-cubin helper
  MAKE_NVFATBIN    path to the SDK cubin-to-fatbin helper
EOF
}

if (($# > 1)); then
    usage >&2
    exit 64
fi
if (($# == 1)) && [[ $1 == -h || $1 == --help ]]; then
    usage
    exit 0
fi

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/../.." && pwd -P)
OUT_DIR=${1:-$SCRIPT_DIR}
[[ $OUT_DIR == /* ]] || OUT_DIR="$PWD/$OUT_DIR"
mkdir -p -- "$OUT_DIR"
OUT_DIR=$(cd -- "$OUT_DIR" && pwd -P)

PTXJIT=${PTXJIT:-$REPO_ROOT/cuda/build/ptxjit}
MAKE_NVFATBIN=${MAKE_NVFATBIN:-$REPO_ROOT/cuda/build/make_nvfatbin}
[[ -x $PTXJIT ]] || { echo "missing PTXJIT helper: $PTXJIT" >&2; exit 1; }
[[ -x $MAKE_NVFATBIN ]] || { echo "missing MAKE_NVFATBIN helper: $MAKE_NVFATBIN" >&2; exit 1; }
[[ -f ${NVJITLINK:-} ]] || { echo 'set NVJITLINK to compatible libnvJitLink.so.12' >&2; exit 1; }
[[ -f ${NVFATBIN:-} ]] || { echo 'set NVFATBIN to NVIDIA libnvfatbin.so.12' >&2; exit 1; }

cubin="$OUT_DIR/legacy_argument_sizes.sm_86.cubin"
fatbin="$OUT_DIR/legacy_argument_sizes.sm_86.nvfatbin"
"$PTXJIT" "$NVJITLINK" "$SCRIPT_DIR/legacy_argument_sizes.ptx" "$cubin"
"$MAKE_NVFATBIN" "$NVFATBIN" "$cubin" "$fatbin" legacy_argument_sizes
shasum -a 256 "$cubin" "$fatbin"
