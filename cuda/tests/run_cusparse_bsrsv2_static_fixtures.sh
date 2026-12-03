#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
CUDA_DIR=$(CDPATH='' cd -- "$SCRIPT_DIR/.." && pwd -P)
OUTPUT_DIR=${1:-"${TMPDIR:-/tmp}/nvk-bsrsv2-static-fixtures"}
CC=${CC:-clang}

: "${OFFICIAL_CUSPARSE_INCLUDE:?set OFFICIAL_CUSPARSE_INCLUDE to the official cuSPARSE include directory}"
: "${CUDA_TOOLKIT_INCLUDE:?set CUDA_TOOLKIT_INCLUDE to the matching official CUDA Toolkit include directory}"
: "${PTXJIT:?set PTXJIT to the sm_86 PTX-to-cubin linker bridge}"
: "${NVJITLINK:?set NVJITLINK to libnvJitLink.so.12}"
: "${LLC:?set LLC to an LLVM llc with the NVPTX backend}"

mkdir -p "$OUTPUT_DIR"
"$CC" -std=c11 -Wall -Wextra -Werror \
    "$SCRIPT_DIR/cusparse_bsrsv2_oracle_test.c" \
    "$SCRIPT_DIR/cusparse_bsrsv2_oracle.c" -lm \
    -o "$OUTPUT_DIR/cusparse_bsrsv2_oracle_test"
"$OUTPUT_DIR/cusparse_bsrsv2_oracle_test"
python3 "$SCRIPT_DIR/cusparse_bsrsv2_complex_oracle.py"

"$CC" -std=c11 -Wall -Wextra -Werror -I "$CUDA_DIR/include" \
    -DNVK_CUSPARSE_BSRSV2_LOCAL_HEADERS \
    -c "$SCRIPT_DIR/cusparse_bsrsv2_official_abi.c" \
    -o "$OUTPUT_DIR/cusparse_bsrsv2_local_abi.o"
"$CC" -std=c11 -Wall -Wextra -Werror -DDISABLE_CUSPARSE_DEPRECATED \
    -DNVK_BSRSV2_ASSERT_OFFICIAL_VERSION \
    -I "$OFFICIAL_CUSPARSE_INCLUDE" -I "$CUDA_TOOLKIT_INCLUDE" \
    -c "$SCRIPT_DIR/cusparse_bsrsv2_official_abi.c" \
    -o "$OUTPUT_DIR/cusparse_bsrsv2_official_abi.o"
"$CC" -std=c11 -Wall -Wextra -Werror -I "$CUDA_DIR/include" -I "$CUDA_DIR" \
    -c "$SCRIPT_DIR/cusparse_bsrsv2_gpu.c" \
    -o "$OUTPUT_DIR/cusparse_bsrsv2_gpu_fixture.o"
"$CC" -std=c11 -Wall -Wextra -Werror -I "$CUDA_DIR/include" -I "$CUDA_DIR" \
    -c "$SCRIPT_DIR/cusparse_bsrsv2_complex_gpu.c" \
    -o "$OUTPUT_DIR/cusparse_bsrsv2_complex_gpu_fixture.o"
"$CC" -std=c11 -Wall -Wextra -Werror -I "$CUDA_DIR/include" -I "$CUDA_DIR" \
    -fsyntax-only "$CUDA_DIR/cusparse_bsrsv2.c"

LLC="$LLC" PTXJIT="$PTXJIT" NVJITLINK="$NVJITLINK" \
    "$CUDA_DIR/kernels/cusparse/rebuild-bsrsv2.sh" "$OUTPUT_DIR"
cmp "$OUTPUT_DIR/bsrsv2.ptx" "$CUDA_DIR/kernels/cusparse/bsrsv2.ptx"
cmp "$OUTPUT_DIR/bsrsv2.sm_86.cubin" \
    "$CUDA_DIR/kernels/cusparse/bsrsv2.sm_86.cubin"
LLC="$LLC" PTXJIT="$PTXJIT" NVJITLINK="$NVJITLINK" \
    "$CUDA_DIR/kernels/cusparse/rebuild-bsrsv2-complex.sh" "$OUTPUT_DIR"
cmp "$OUTPUT_DIR/bsrsv2_complex.ptx" \
    "$CUDA_DIR/kernels/cusparse/bsrsv2_complex.ptx"
cmp "$OUTPUT_DIR/bsrsv2_complex.sm_86.cubin" \
    "$CUDA_DIR/kernels/cusparse/bsrsv2_complex.sm_86.cubin"
printf 'BSRsv2 local/official ABI, complex Python oracle, fixtures and sm_86 kernel checks passed\n'
