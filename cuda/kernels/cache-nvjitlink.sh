#!/bin/bash
# Explicitly cache the hash-pinned x86-64 Linux nvJitLink runtime for PTX JIT.
set -euo pipefail

URL_WHEEL="https://files.pythonhosted.org/packages/46/0c/c75bbfb967457a0b7670b8ad267bfc4fffdf341c074e0a80db06c24ccfd4/nvidia_nvjitlink_cu12-12.9.86-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl"
SHA_WHEEL="e3f1171dbdc83c5932a45f0f4c99180a70de9bd2718c1ab77d14104f6d7147f9"
JITLINK_MEMBER="nvidia/nvjitlink/lib/libnvJitLink.so.12"
SHA_JITLINK="02d3acb5fe598dd20f0fca3cc03734ad164037a22747a01900561a42d0b8448f"
CACHE_DIR="${HOME}/Library/Caches/GeekAudio/NVK-CUDA/nvJitLink-12.9.86"
CACHE_LIBRARY="$CACHE_DIR/libnvJitLink.so.12"

fail() { echo "cache-nvjitlink.sh: $*" >&2; exit 1; }
sha256() { shasum -a 256 "$1" | awk '{print $1}'; }

mkdir -p "$CACHE_DIR"
[ ! -L "$CACHE_DIR" ] || fail "cache destination must not be a symbolic link"
chmod 700 "$CACHE_DIR"

if [ -e "$CACHE_LIBRARY" ]; then
  ACTUAL=$(sha256 "$CACHE_LIBRARY")
  [ "$ACTUAL" = "$SHA_JITLINK" ] || fail "cached nvJitLink SHA-256 mismatch: $ACTUAL"
  echo "Verified cached nvJitLink: $CACHE_LIBRARY"
  exit 0
fi

WORK=$(mktemp -d "$CACHE_DIR/.nvjitlink.XXXXXX")
chmod 700 "$WORK"
cleanup() { rm -rf "$WORK"; }
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

curl -fL --proto '=https' --tlsv1.2 --retry 3 --connect-timeout 20 -sS \
  -o "$WORK/nvjitlink.whl" "$URL_WHEEL"
ACTUAL=$(sha256 "$WORK/nvjitlink.whl")
[ "$ACTUAL" = "$SHA_WHEEL" ] || fail "PyPI wheel SHA-256 mismatch: $ACTUAL"

unzip -p "$WORK/nvjitlink.whl" "$JITLINK_MEMBER" > "$WORK/libnvJitLink.so.12"
ACTUAL=$(sha256 "$WORK/libnvJitLink.so.12")
[ "$ACTUAL" = "$SHA_JITLINK" ] || fail "nvJitLink library SHA-256 mismatch: $ACTUAL"
chmod 700 "$WORK/libnvJitLink.so.12"
printf 'Source: nvidia-nvjitlink-cu12 12.9.86\nPyPI wheel SHA-256: %s\nMember: %s\nExtracted library SHA-256: %s\n' \
  "$SHA_WHEEL" "$JITLINK_MEMBER" "$SHA_JITLINK" > "$WORK/PROVENANCE.txt"
chmod 600 "$WORK/PROVENANCE.txt"

if ! ln "$WORK/libnvJitLink.so.12" "$CACHE_LIBRARY"; then
  [ -f "$CACHE_LIBRARY" ] || fail "could not install the cached library"
  ACTUAL=$(sha256 "$CACHE_LIBRARY")
  [ "$ACTUAL" = "$SHA_JITLINK" ] || fail "another file occupies the cache path"
fi
if [ ! -e "$CACHE_DIR/PROVENANCE.txt" ]; then
  ln "$WORK/PROVENANCE.txt" "$CACHE_DIR/PROVENANCE.txt" || true
fi
echo "Cached verified nvJitLink: $CACHE_LIBRARY"
