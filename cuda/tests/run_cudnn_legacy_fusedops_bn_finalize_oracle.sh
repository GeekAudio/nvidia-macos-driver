#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cudnn-bn-finalize-oracle.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT INT TERM

CC=${CC:-cc}
"$CC" -std=c11 -Wall -Wextra -Werror -O2 \
  "$SCRIPT_DIR/cudnn_legacy_fusedops_bn_finalize_oracle.c" \
  -lm -o "$TEMP_DIR/bn-finalize-oracle"
"$TEMP_DIR/bn-finalize-oracle"
