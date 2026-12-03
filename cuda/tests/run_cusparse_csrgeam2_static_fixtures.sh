#!/bin/sh
set -eu

script_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
cuda_dir=$(CDPATH='' cd -- "$script_dir/.." && pwd -P)
out_dir=${1:-"${TMPDIR:-/tmp}/nvk-csrgeam2-static-fixtures"}
clang=${CLANG:-clang}

: "${OFFICIAL_CUSPARSE_INCLUDE:?set OFFICIAL_CUSPARSE_INCLUDE to the official cuSPARSE include directory}"
: "${CUDA_TOOLKIT_INCLUDE:?set CUDA_TOOLKIT_INCLUDE to the matching official CUDA Toolkit include directory}"
: "${PTXJIT:?set PTXJIT to the sm_86 PTX-to-cubin linker bridge}"
: "${NVJITLINK:?set NVJITLINK to libnvJitLink.so.12}"
: "${LLC:?set LLC to an LLVM llc with the NVPTX backend}"

mkdir -p "$out_dir"
"$clang" -std=c11 -Wall -Wextra -Werror \
    "$script_dir/cusparse_csrgeam2_oracle_test.c" \
    "$script_dir/cusparse_csrgeam2_oracle.c" -lm \
    -o "$out_dir/cusparse_csrgeam2_oracle"
"$out_dir/cusparse_csrgeam2_oracle"

"$clang" -std=c11 -Wall -Wextra -Werror -I "$cuda_dir/include" -I "$cuda_dir" \
    -c "$script_dir/cusparse_csrgeam2_official_abi.c" \
    -o "$out_dir/cusparse_csrgeam2_local_abi.o"
"$clang" -std=c11 -Wall -Wextra -Werror -DDISABLE_CUSPARSE_DEPRECATED \
    -I "$OFFICIAL_CUSPARSE_INCLUDE" -I "$CUDA_TOOLKIT_INCLUDE" \
    -c "$script_dir/cusparse_csrgeam2_official_abi.c" \
    -o "$out_dir/cusparse_csrgeam2_official_abi.o"
"$clang" -std=c11 -Wall -Wextra -Werror -I "$cuda_dir/include" -I "$cuda_dir" \
    -c "$script_dir/cusparse_csrgeam2_gpu.c" \
    -o "$out_dir/cusparse_csrgeam2_gpu_fixture.o"
"$clang" -std=c11 -Wall -Wextra -Werror -I "$cuda_dir/include" -I "$cuda_dir" \
    -fsyntax-only "$cuda_dir/tests/cusparse_legacy_gpu.c"

CLANG="$clang" LLC="$LLC" PTXJIT="$PTXJIT" NVJITLINK="$NVJITLINK" \
    "$cuda_dir/kernels/cusparse/rebuild-legacy.sh" "$out_dir"
printf 'CSRGEAM2 static ABI, CPU oracle, GPU fixture compile, and sm_86 cubin checks passed\n'
