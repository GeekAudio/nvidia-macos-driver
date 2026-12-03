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
        EXPECTED_PTX_SHA256=6debfb44b1691acccd480a7616d1a34a6ffd4c53d78fd59fd61d803af6809a1f
        EXPECTED_CUBIN_SHA256=9fc5767e7d60ac52db20ae404fd31bd4980f2815ad45145a7357fd6f4ec7bd19
        ;;
    resample)
        NAME=resample_f32
        PARAMETER_BYTES=200
        set -- -DNVK_CUDNN_RESAMPLE
        EXPECTED_PTX_SHA256=36639fef9949810d6ffa2a6bf084609aadb13a33165008556c1e1739ca6a4514
        EXPECTED_CUBIN_SHA256=2cc374bc9b60b4f6aa1beca0a0bd1c683bd9b3adea12a970781a45aa9b7616d9
        ;;
    resample3d)
        NAME=resample3d_f32
        PARAMETER_BYTES=240
        set -- -DNVK_CUDNN_RESAMPLE_3D
        EXPECTED_PTX_SHA256=9b9b15f4760ef5322da47cbf24f3ae1b80d66a33182ff12ff61298b946c77976
        EXPECTED_CUBIN_SHA256=dfb3735f78098796343c152357b9f8eaa75add6de1becc1480682cfdf83a8f37
        ;;
    *)
        echo "usage: $0 [pooling|resample|resample3d]" >&2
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
