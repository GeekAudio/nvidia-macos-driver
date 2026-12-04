#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
OUTPUT=${1:-"$SCRIPT_DIR/pointwise_f32.ptx"}

if [ ! -r "$SCRIPT_DIR/../philox4x32.h" ]; then
    echo "missing shared Philox device header: $SCRIPT_DIR/../philox4x32.h" >&2
    exit 1
fi

"$SCRIPT_DIR/build_ptx.sh" "$SCRIPT_DIR/pointwise_f32.cu" "$OUTPUT"
