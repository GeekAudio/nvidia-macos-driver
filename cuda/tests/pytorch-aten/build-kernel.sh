#!/usr/bin/env bash
set -euo pipefail

: "${PYTORCH_SOURCE:?set PYTORCH_SOURCE to the pinned PyTorch source tree}"
: "${BUILD_OUT:?set BUILD_OUT to a scratch build directory}"
: "${C10_BUILD:?set C10_BUILD to the matching pytorch-c10 build directory}"
: "${CUDA_SDK:?set CUDA_SDK to the versioned NVK CUDA SDK directory}"
: "${CUBLAS_INCLUDE:?set CUBLAS_INCLUDE to the official cuBLAS include directory}"
: "${CUSPARSE_INCLUDE:?set CUSPARSE_INCLUDE to the official cuSPARSE include directory}"
: "${CUSOLVER_INCLUDE:?set CUSOLVER_INCLUDE to the official cuSOLVER include directory}"

aten="$PYTORCH_SOURCE/aten/src/ATen"
kernel="$aten/native/cuda/ActivationHardshrinkKernel.cu"
expected=a80f3bb731a5c0a712ad39a0a66bac67d8ca04f7895d2af0db3fb6f631d36300
actual=$(shasum -a 256 "$kernel")
if [[ ${actual%% *} != "$expected" ]]; then
    printf 'ActivationHardshrinkKernel.cu differs from the PyTorch v2.8.0 input\n' >&2
    exit 1
fi
backward_kernel="$aten/native/cuda/ActivationSoftshrinkKernel.cu"
backward_expected=f494ebf1e635c27e6e2f23e7e935a7d0899e3b8ff528b883a79ac6e92eae4b98
backward_actual=$(shasum -a 256 "$backward_kernel")
if [[ ${backward_actual%% *} != "$backward_expected" ]]; then
    printf 'ActivationSoftshrinkKernel.cu differs from the PyTorch v2.8.0 input\n' >&2
    exit 1
fi

generated="$BUILD_OUT/generated"
hardshrink_temps="$BUILD_OUT/kernel/hardshrink"
backward_temps="$BUILD_OUT/kernel/shrink_backward"
mkdir -p "$generated/ATen/cuda" "$generated/aoti" "$BUILD_OUT/kernel" \
    "$hardshrink_temps" "$backward_temps" "$BUILD_OUT/tmp"
export TMPDIR="$BUILD_OUT/tmp"
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PYTORCH_SOURCE${PYTHONPATH:+:$PYTHONPATH}" \
    "${PYTHON:-python3}" -m torchgen.gen --source-path "$aten" \
    --install-dir "$generated/ATen" --aoti-install-dir "$generated/aoti" \
    --per-operator-headers --backend-whitelist CUDA \
    --op-registration-whitelist aten::hardshrink aten::hardshrink_backward aten::empty aten::empty_strided \
    --generate headers sources

# Configure headers for this source slice. No optional CPU or CUDA math library
# is linked by the operation itself. Its transitive CUDA headers still need
# the vendor declarations.
sed -E -e 's/@AT_PARALLEL_NATIVE@/1/' -e 's/@[A-Z0-9_]+@/0/g' \
    "$aten/Config.h.in" > "$generated/ATen/Config.h"
sed -E -e 's/@NVCC_FLAGS_EXTRA@//' -e 's/@[A-Z0-9_]+@/0/g' \
    "$aten/cuda/CUDAConfig.h.in" > "$generated/ATen/cuda/CUDAConfig.h"

NVK_SAVE_COMPILE_TEMPS="$hardshrink_temps" "$CUDA_SDK/bin/compile-cu-object" \
    -std=c++17 -O2 -DNDEBUG -DUSE_CUDA -DAT_PER_OPERATOR_HEADERS \
    -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ \
    -D__CUDA_NO_HALF2_OPERATORS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ \
    -I"$generated" -I"$C10_BUILD" -I"$PYTORCH_SOURCE" -I"$PYTORCH_SOURCE/aten/src" \
    -isystem "$CUBLAS_INCLUDE" -isystem "$CUSPARSE_INCLUDE" -isystem "$CUSOLVER_INCLUDE" \
    -c "$kernel" -o "$BUILD_OUT/kernel/hardshrink.o"
NVK_SAVE_COMPILE_TEMPS="$backward_temps" "$CUDA_SDK/bin/compile-cu-object" \
    -std=c++17 -O2 -DNDEBUG -DUSE_CUDA -DAT_PER_OPERATOR_HEADERS \
    -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ \
    -D__CUDA_NO_HALF2_OPERATORS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ \
    -I"$generated" -I"$C10_BUILD" -I"$PYTORCH_SOURCE" -I"$PYTORCH_SOURCE/aten/src" \
    -isystem "$CUBLAS_INCLUDE" -isystem "$CUSPARSE_INCLUDE" -isystem "$CUSOLVER_INCLUDE" \
    -c "$backward_kernel" -o "$BUILD_OUT/kernel/shrink_backward.o"

file "$BUILD_OUT/kernel/hardshrink.o"
file "$BUILD_OUT/kernel/shrink_backward.o"

# Check the compiled object against the installed Runtime, including compiler ABI
# exports that do not appear in CUDA's public Runtime header.
LC_ALL=C nm -uj "$BUILD_OUT/kernel/hardshrink.o" "$BUILD_OUT/kernel/shrink_backward.o" \
    | LC_ALL=C sort -u | awk '/^_+cuda/ { print }' > "$BUILD_OUT/kernel/runtime-imports.txt"
if [[ ! -s "$BUILD_OUT/kernel/runtime-imports.txt" ]]; then
    printf 'The Hardshrink object has no CUDA Runtime imports\n' >&2
    exit 1
fi
LC_ALL=C nm -gUj "$CUDA_SDK/bin/libcudart_nvk.dylib" | LC_ALL=C sort -u \
    > "$BUILD_OUT/kernel/runtime-exports.txt"
missing=$(LC_ALL=C comm -23 "$BUILD_OUT/kernel/runtime-imports.txt" \
    "$BUILD_OUT/kernel/runtime-exports.txt")
if [[ -n "$missing" ]]; then
    printf 'Missing CUDA Runtime exports:\n%s\n' "$missing" >&2
    exit 1
fi
printf 'CUDA Runtime imports covered by the SDK:\n'
cat "$BUILD_OUT/kernel/runtime-imports.txt"
