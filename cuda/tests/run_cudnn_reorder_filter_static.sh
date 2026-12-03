#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "$0")/../.." && pwd)"
tmpdir="$(mktemp -d "${TMPDIR:-/tmp}/cudnn-reorder-filter.XXXXXX")"
trap 'rm -rf "$tmpdir"' EXIT

clang -Wall -Wextra -Werror -std=c11 \
  -I"$repo_root/cuda/include" \
  "$repo_root/cuda/tests/cudnn_reorder_filter_abi.c" \
  -o "$tmpdir/abi"
"$tmpdir/abi"

clang -Wall -Wextra -Werror -std=c11 \
  "$repo_root/cuda/tests/cudnn_reorder_filter_no_reorder_oracle.c" \
  -o "$tmpdir/oracle"
"$tmpdir/oracle"

clang -O2 -g -Wall -Wextra -Werror -std=c11 \
  -I"$repo_root/cuda/include" -I"$repo_root/cuda" \
  -c "$repo_root/cuda/cudnn_api.c" \
  -o "$tmpdir/cudnn_api.o"

echo "PASS cuDNN reorder filter ABI, CPU oracle, and API compile"
