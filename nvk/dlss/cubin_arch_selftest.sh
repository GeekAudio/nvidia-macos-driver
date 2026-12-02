#!/bin/sh
set -eu

if [ "$#" -ne 4 ]; then
   echo "usage: $0 <generated Mesa source> <ABI 7 sm86/virtual-sm52 cubin> <ABI 7 sm86 cubin> <ABI 8 sm86 cubin>" >&2
   exit 2
fi

mesa_source=$1
abi7_cubin=$2
abi7_native_cubin=$3
abi8_cubin=$4
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
defs="$mesa_source/src/nouveau/cubin/nv_cubin_defs.h"
[ -f "$defs" ] || { echo "missing generated Mesa header: $defs" >&2; exit 2; }

tmp_dir=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cubin-arch.XXXXXX")
trap 'rm -rf "$tmp_dir"' EXIT HUP INT TERM
# Mesa's pre-existing parser has one signed-loop comparison and its log header
# warns in non-MESA_DEBUG stand-alone builds; keep all other warnings fatal.
${CC:-cc} -std=c11 -Wall -Wextra -Werror -Wno-unused-parameter -Wno-sign-compare \
   -I"$(dirname "$defs")" \
   -I"$mesa_source/src" -I"$mesa_source/src/nouveau/cubin/macos" \
   "$script_dir/cubin_arch_selftest.c" \
   "$mesa_source/src/nouveau/cubin/nv_cubin.c" \
   "$mesa_source/src/nouveau/cubin/macos/nv_libelf_mini.c" \
   -o "$tmp_dir/cubin_arch_selftest"
"$tmp_dir/cubin_arch_selftest" "$abi7_cubin" "$abi7_native_cubin" "$abi8_cubin"
