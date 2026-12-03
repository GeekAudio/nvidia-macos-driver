#!/bin/sh
set -eu

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cuda_dir=$(CDPATH= cd -- "$script_dir/.." && pwd)
if [ ! -f "$cuda_dir/context_thread_state.c" ]; then
    cuda_dir="$cuda_dir/cuda"
fi
temporary_dir=$(mktemp -d "${TMPDIR:-/tmp}/cuda-context-tls.XXXXXX")
trap 'rm -rf "$temporary_dir"' EXIT HUP INT TERM

${CC:-cc} -std=c11 -Wall -Wextra -Werror -pthread \
    -I"$cuda_dir" \
    "$cuda_dir/context_thread_state.c" \
    "$script_dir/context_thread_state_host.c" \
    -o "$temporary_dir/context-thread-state-host"
"$temporary_dir/context-thread-state-host"
