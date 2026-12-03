#!/bin/sh
set -eu
script_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
repo_root=$(CDPATH='' cd -- "$script_dir/../.." && pwd -P)
tmp=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cusparse-thread-cpu.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT HUP INT TERM

"${CC:-clang}" -std=c11 -Wall -Wextra -Werror -ffunction-sections -fdata-sections \
    -I "$repo_root/cuda/include" -I "$repo_root/cuda" -Wl,-dead_strip \
    "$repo_root/cuda/cusparse_threading.c" \
    "$repo_root/cuda/cusparse_api.c" \
    "$repo_root/cuda/cusparse_legacy.c" \
    "$repo_root/cuda/cusparse_bsrsv2.c" \
    "$repo_root/cuda/cusparse_bsrsm2.c" \
    "$script_dir/cusparse_api_thread_cpu.c" \
    -o "$tmp/cusparse_api_thread_cpu"
"$tmp/cusparse_api_thread_cpu"
