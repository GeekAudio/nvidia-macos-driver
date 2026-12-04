#!/bin/sh
set -eu

if [ "$#" -gt 1 ]; then
    echo "usage: $0 [CUDA-12.9-include-directory]" >&2
    exit 2
fi

candidate_cuda_dir=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
test_dir="$candidate_cuda_dir/tests"
build_dir=${NVK_STREAM_METADATA_BUILD_DIR:-"$candidate_cuda_dir/build/stream-metadata-tests"}
cc=${CC:-clang}
mkdir -p "$build_dir"

"$cc" -std=c11 -Wall -Wextra -Werror -pthread \
    -I"$candidate_cuda_dir" \
    "$test_dir/stream_metadata_ids_cpu.c" \
    "$candidate_cuda_dir/context_thread_state.c" \
    -o "$build_dir/stream_metadata_ids_cpu"
"$build_dir/stream_metadata_ids_cpu"

for mode in normal ptds; do
    flags=
    if [ "$mode" = ptds ]; then
        flags=-DCUDA_API_PER_THREAD_DEFAULT_STREAM
    fi
    "$cc" -fsyntax-only -std=c11 -Wall -Wextra -Werror $flags \
        -I"$candidate_cuda_dir/include" \
        "$test_dir/stream_metadata_local_driver_abi.c"
    "$cc" -fsyntax-only -std=c11 -Wall -Wextra -Werror $flags \
        -I"$candidate_cuda_dir/include" \
        "$test_dir/stream_metadata_local_runtime_abi.c"
done

if [ "$#" -eq 1 ]; then
    "$cc" -fsyntax-only -std=c11 -Wall -Wextra -Werror \
        -I"$1" \
        "$test_dir/stream_metadata_cuda129_typedefs.c"
    printf '%s\n' 'PASS: CUDA 12.9 versioned typedefs compile'
else
    printf '%s\n' 'SKIP: optional CUDA 12.9 vendor typedef compile (no header path supplied)'
fi

printf '%s\n' 'PASS: local Driver/Runtime normal/PTDS declarations compile'
