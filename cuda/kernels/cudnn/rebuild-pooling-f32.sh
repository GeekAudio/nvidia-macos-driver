#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
REPO_ROOT=$(CDPATH='' cd -- "$SCRIPT_DIR/../../.." && pwd -P)
CLANG=${CLANG:-clang}
LLC=${LLC:-llc}
PTXJIT=${PTXJIT:-"$REPO_ROOT/cuda/build/ptxjit"}
NVJITLINK=${NVJITLINK:-"$REPO_ROOT/cuda/build/nvvm-probe/libnvJitLink.so.12"}
case "${1:-pooling}" in
    pooling)
        NAME=pooling_f32
        PARAMETER_BYTES=168
        EXPECTED_PTX_SHA256=d04ddbfbb7cfc1152f16f0477dc358d8000f0503f20e9b262d8c078a3945bb0b
        EXPECTED_CUBIN_SHA256=b231e0e5b722e1abd258707649106c7c5d66d35ec349426ea397f05e1481823a
        ;;
    resample)
        NAME=resample_f32
        PARAMETER_BYTES=200
        set -- -DNVK_CUDNN_RESAMPLE
        EXPECTED_PTX_SHA256=c17218553ed7eccba81528c654179b3e3b8407a55d967496f2678efdcfb2fae8
        EXPECTED_CUBIN_SHA256=36f04810c43e6f6e8ec122299e28731e633757bbebb724554a81c3224442f066
        ;;
    *)
        echo "usage: $0 [pooling|resample]" >&2
        exit 2
        ;;
esac
if [ "$NAME" = pooling_f32 ]; then set --; fi
PTX_OUTPUT=${PTX_OUTPUT:-"$SCRIPT_DIR/$NAME.ptx"}
CUBIN_OUTPUT=${CUBIN_OUTPUT:-"$SCRIPT_DIR/$NAME.sm_86.cubin"}

if [ ! -x "$PTXJIT" ]; then
    echo "missing PTXJIT helper: $PTXJIT" >&2
    exit 1
fi
if [ ! -f "$NVJITLINK" ]; then
    echo "missing NVJITLINK library: $NVJITLINK" >&2
    exit 1
fi

TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cudnn-pooling.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM
mkdir -p "$(dirname "$PTX_OUTPUT")" "$(dirname "$CUBIN_OUTPUT")"

"$CLANG" --cuda-device-only --cuda-gpu-arch=sm_86 -nocudainc -nocudalib \
    '-D__global__=__attribute__((global))' \
    "$@" -include __clang_cuda_builtin_vars.h -I "$SCRIPT_DIR" \
    -O2 -ffp-contract=off -S -emit-llvm \
    "$SCRIPT_DIR/pooling_f32.cu" -o "$TEMP_DIR/device.ll"
"$LLC" -march=nvptx64 -mcpu=sm_86 -mattr=+ptx71 -O=2 \
    "$TEMP_DIR/device.ll" -o "$PTX_OUTPUT"

grep -Fqx '.target sm_86' "$PTX_OUTPUT"
grep -Eq "^[[:space:]]*\.visible[[:space:]]+\.entry[[:space:]]+nvk_cudnn_$NAME" \
    "$PTX_OUTPUT"
grep -Eq "\.param[[:space:]]+\.align[[:space:]]+8[[:space:]]+\.b8[[:space:]]+[^[:space:]]+\[$PARAMETER_BYTES\]" \
    "$PTX_OUTPUT"
if grep -Eq '^[[:space:]]*call([[:space:].]|$)|^[[:space:]]*\.extern|^[[:space:]]*\.callprototype' \
    "$PTX_OUTPUT"; then
    echo "pooling PTX unexpectedly contains calls or external symbols" >&2
    exit 1
fi

"$PTXJIT" "$NVJITLINK" "$PTX_OUTPUT" "$CUBIN_OUTPUT"

MAGIC=$(od -An -N6 -tx1 "$CUBIN_OUTPUT" | tr -d ' \n')
MACHINE=$(od -An -j18 -N2 -tx1 "$CUBIN_OUTPUT" | tr -d ' \n')
ABI_VERSION=$(od -An -j8 -N1 -tx1 "$CUBIN_OUTPUT" | tr -d ' \n')
SM_FLAG=$(od -An -j48 -N1 -tx1 "$CUBIN_OUTPUT" | tr -d ' \n')

[ "$MAGIC" = "7f454c460201" ] || {
    echo "output is not a little-endian ELF64 cubin" >&2
    exit 1
}
[ "$MACHINE" = "be00" ] || {
    echo "ELF machine is not NVIDIA CUDA" >&2
    exit 1
}
[ "$ABI_VERSION" = "07" ] || {
    echo "ELF ABI version is 0x$ABI_VERSION, expected ABI 7" >&2
    exit 1
}
[ "$SM_FLAG" = "56" ] || {
    echo "ELF physical SM flag is 0x$SM_FLAG, expected EF_CUDA_SM86=0x56" >&2
    exit 1
}

PTX_SHA256=$(shasum -a 256 "$PTX_OUTPUT" | awk '{print $1}')
CUBIN_SHA256=$(shasum -a 256 "$CUBIN_OUTPUT" | awk '{print $1}')
[ "$PTX_SHA256" = "$EXPECTED_PTX_SHA256" ] || {
    echo "PTX hash differs from the checked-in fixture: $PTX_SHA256" >&2
    exit 1
}
[ "$CUBIN_SHA256" = "$EXPECTED_CUBIN_SHA256" ] || {
    echo "cubin hash differs from the checked-in fixture: $CUBIN_SHA256" >&2
    exit 1
}
printf '%s  %s\n%s  %s\n' \
    "$PTX_SHA256" "$PTX_OUTPUT" "$CUBIN_SHA256" "$CUBIN_OUTPUT"
