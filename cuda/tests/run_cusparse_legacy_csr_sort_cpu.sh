#!/bin/sh
set -eu
script_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
tmp=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cusparse-csr-sort-cpu.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT HUP INT TERM
"${CC:-clang}" -std=c11 -Wall -Wextra -Werror \
    "$script_dir/cusparse_legacy_csr_sort_cpu.c" -o "$tmp/cusparse_legacy_csr_sort_cpu"
"$tmp/cusparse_legacy_csr_sort_cpu"
