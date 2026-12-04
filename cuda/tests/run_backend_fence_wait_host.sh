#!/bin/sh
set -eu

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cuda_dir=$(CDPATH= cd -- "$script_dir/.." && pwd)
temporary_dir=$(mktemp -d "${TMPDIR:-/tmp}/cuda-backend-fence-wait.XXXXXX")
trap 'rm -rf "$temporary_dir"' EXIT HUP INT TERM

${CC:-cc} -std=c11 -Wall -Wextra -Werror -pthread \
    -I"${VULKAN_HEADERS:-$HOME/Vulkan-Headers/include}" \
    -I"$cuda_dir" \
    "$script_dir/backend_fence_wait_host.c" "$cuda_dir/calibrated_clock.c" \
    "$cuda_dir/kernel_trace_queue.c" "$cuda_dir/trace_correlation.c" \
    "$cuda_dir/va_guard.c" \
    -o "$temporary_dir/backend-fence-wait-host"
"$temporary_dir/backend-fence-wait-host"
