#!/bin/sh
set -eu
script_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
repo_root=$(CDPATH='' cd -- "$script_dir/../.." && pwd -P)
tmp=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cusparse-legacy-cpu.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT HUP INT TERM

"${CC:-clang}" -std=c11 -Wall -Wextra -Werror -ffunction-sections -fdata-sections \
    -I "$repo_root/cuda/include" -I "$repo_root/cuda" -Wl,-dead_strip \
    "$repo_root/cuda/cusparse_threading.c" \
    "$repo_root/cuda/cusparse_legacy.c" \
    "$script_dir/cusparse_legacy_descriptor_cpu.c" \
    -o "$tmp/cusparse_legacy_descriptor_cpu"
"$tmp/cusparse_legacy_descriptor_cpu"
echo 'cuSPARSE legacy descriptor CPU regression passed'
