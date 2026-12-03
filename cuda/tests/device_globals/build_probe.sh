#!/bin/sh
set -eu

if [ "$#" -ne 1 ]; then
    echo "Usage: $0 <output.cubin>" >&2
    exit 64
fi

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
repo_root=$(CDPATH= cd -- "$script_dir/../../.." && pwd -P)
ptxjit=${PTXJIT:-$repo_root/cuda/build/ptxjit}
nvjitlink=${NVK_CUDA_NVJITLINK:-}
output=$1

if [ ! -x "$ptxjit" ]; then
    echo "PTXJIT is not executable: $ptxjit" >&2
    exit 66
fi
if [ -z "$nvjitlink" ] || [ ! -f "$nvjitlink" ]; then
    echo "Set NVK_CUDA_NVJITLINK to NVIDIA CUDA 12.9 x86-64 libnvJitLink.so.12" >&2
    exit 66
fi

mkdir -p "$(dirname -- "$output")"
"$ptxjit" "$nvjitlink" "$script_dir/device_globals_probe.ptx" "$output"
