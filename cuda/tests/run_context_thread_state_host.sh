#!/bin/sh
set -eu

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
source_root=$(CDPATH= cd -- "$script_dir/.." && pwd)
cuda_dir="$source_root"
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

${CC:-cc} -std=c11 -Wall -Wextra -Werror -ffunction-sections -fdata-sections \
    -I"$cuda_dir" -I"$source_root" -I"$source_root/include" \
    "$cuda_dir/runtime_api.c" \
    "$script_dir/runtime_context_destroyed_error_host.c" \
    -Wl,-dead_strip -o "$temporary_dir/runtime-context-error-host"
"$temporary_dir/runtime-context-error-host"
