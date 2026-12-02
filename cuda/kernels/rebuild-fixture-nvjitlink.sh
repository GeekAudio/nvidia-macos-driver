#!/bin/bash
# rebuild-fixture-nvjitlink.sh <output-directory>
# Optional: regenerate the sm_86 fixture from PTX with hash-pinned NVIDIA nvJitLink.
set -euo pipefail

OUT=${1:?usage: ./cuda/kernels/rebuild-fixture-nvjitlink.sh <output-directory>}
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
REPO_ROOT=${NVK_REPO_ROOT:-$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)}
DLSS_DIR="$REPO_ROOT/dlss"

URL_WHEEL="https://files.pythonhosted.org/packages/46/0c/c75bbfb967457a0b7670b8ad267bfc4fffdf341c074e0a80db06c24ccfd4/nvidia_nvjitlink_cu12-12.9.86-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl"
SHA_WHEEL="e3f1171dbdc83c5932a45f0f4c99180a70de9bd2718c1ab77d14104f6d7147f9"
JITLINK_MEMBER="nvidia/nvjitlink/lib/libnvJitLink.so.12"
SHA_JITLINK="02d3acb5fe598dd20f0fca3cc03734ad164037a22747a01900561a42d0b8448f"
SHA_CUBIN="a336cfd476527d3cbf2b34941a4528c20f1a5c28257c36062e6f10bb6998256e"

fail() { echo "rebuild-fixture-nvjitlink.sh: $*" >&2; exit 1; }

PTX_TARGETS=$(awk '$1 == ".target" { if (count++) printf ","; printf "%s", $2 }' "$SCRIPT_DIR/vector_add.ptx")
[ "$PTX_TARGETS" = "sm_86" ] || fail "PTX target must be exactly sm_86 (got ${PTX_TARGETS:-none})"

mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
WORK=$(mktemp -d "${TMPDIR:-/tmp}/nvdriver-vector-add.XXXXXX")
chmod 700 "$WORK"
cleanup() { rm -rf "$WORK"; }
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

curl -fL --proto '=https' --tlsv1.2 --retry 3 --connect-timeout 20 -sS \
  -o "$WORK/nvjitlink.whl" "$URL_WHEEL"
ACTUAL=$(shasum -a 256 "$WORK/nvjitlink.whl" | awk '{print $1}')
[ "$ACTUAL" = "$SHA_WHEEL" ] || fail "nvJitLink wheel SHA-256 mismatch: $ACTUAL"
unzip -p "$WORK/nvjitlink.whl" "$JITLINK_MEMBER" > "$WORK/libnvJitLink.so.12"
ACTUAL=$(shasum -a 256 "$WORK/libnvJitLink.so.12" | awk '{print $1}')
[ "$ACTUAL" = "$SHA_JITLINK" ] || fail "nvJitLink library SHA-256 mismatch: $ACTUAL"

clang -O2 -arch x86_64 -mmacosx-version-min=12.0 -I "$DLSS_DIR" \
  -o "$WORK/ptxjit" "$SCRIPT_DIR/ptxjit.c" "$DLSS_DIR/elfhost.c" "$DLSS_DIR/lnxlibc.c" -liconv
"$WORK/ptxjit" "$WORK/libnvJitLink.so.12" "$SCRIPT_DIR/vector_add.ptx" "$OUT/vector_add.sm_86.cubin"

MAGIC=$(od -An -N6 -tx1 "$OUT/vector_add.sm_86.cubin" | tr -d ' \n')
MACHINE=$(od -An -j18 -N2 -tx1 "$OUT/vector_add.sm_86.cubin" | tr -d ' \n')
[ "$MAGIC" = "7f454c460201" ] || fail "output is not a little-endian ELF64 cubin (header $MAGIC)"
[ "$MACHINE" = "be00" ] || fail "ELF machine is not NVIDIA CUDA (e_machine bytes $MACHINE)"
# LLVM's public NVPTX ELF flags assign EF_CUDA_SM86=0x56 to the low byte;
# e_flags[23:16] is the virtual SM and may differ from the hardware SM.
SM_FLAG=$(od -An -j48 -N1 -tx1 "$OUT/vector_add.sm_86.cubin" | tr -d ' \n')
[ "$SM_FLAG" = "56" ] || fail "ELF physical SM flag is 0x$SM_FLAG, expected 0x56"
ACTUAL=$(shasum -a 256 "$OUT/vector_add.sm_86.cubin" | awk '{print $1}')
[ "$ACTUAL" = "$SHA_CUBIN" ] || fail "cubin SHA-256 differs from the fixture: $ACTUAL"
echo "$ACTUAL  $OUT/vector_add.sm_86.cubin"
file "$OUT/vector_add.sm_86.cubin"
