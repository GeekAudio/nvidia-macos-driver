#!/bin/sh
set -eu

if [ "$#" -ne 2 ]; then
    echo "Usage: $0 <cuda-sdk-bin> <output-executable>" >&2
    exit 64
fi

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
repo_root=$(CDPATH= cd -- "$script_dir/../../.." && pwd -P)
sdk_bin=$1
output=$2
cc=${CC:-clang}

if ! command -v "$cc" >/dev/null 2>&1; then
    echo "C compiler not found: $cc" >&2
    exit 127
fi
if [ ! -f "$sdk_bin/libcuda_nvk.dylib" ]; then
    echo "CUDA Driver library not found under: $sdk_bin" >&2
    exit 66
fi

mkdir -p "$(dirname -- "$output")"
"$cc" -std=c11 -Wall -Wextra -Werror -I"$repo_root/cuda/include" \
    "$script_dir/driver_device_globals.c" -L"$sdk_bin" -lcuda_nvk \
    -Wl,-rpath,"$sdk_bin" -o "$output"
