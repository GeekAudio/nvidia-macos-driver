#!/bin/sh
set -eu

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
temporary_dir=$(mktemp -d "${TMPDIR:-/tmp}/cuda-init-coordinator.XXXXXX")
trap 'rm -rf "$temporary_dir"' EXIT HUP INT TERM

${CC:-cc} -std=c11 -Wall -Wextra -Werror -pthread \
    -I"$script_dir/.." -I"$script_dir/../cuda" \
    "$script_dir/init_coordinator_host.c" \
    -o "$temporary_dir/init-coordinator-host"
"$temporary_dir/init-coordinator-host"
