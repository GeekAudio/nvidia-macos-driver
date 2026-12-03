#!/usr/bin/env bash
set -euo pipefail

source_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
cmake_bin="${CMAKE_BIN:-cmake}"

for name in CUDA_SDK CLANG LLC MACOS_SYSROOT CUDA_RUNTIME_INCLUDE \
    CUDA_CRT_INCLUDE CCCL_INCLUDE CURAND_INCLUDE CUDA_LIBDEVICE NVJITLINK NVFATBIN; do
    if [[ -z "${!name:-}" ]]; then
        printf 'Set %s to the matching CUDA/LLVM input described in README.md\n' "$name" >&2
        exit 2
    fi
done

for path in \
    "$CUDA_SDK/bin/compile-cu-object" \
    "$CUDA_SDK/bin/libcudart_nvk.dylib" \
    "$CUDA_RUNTIME_INCLUDE/cuda_runtime.h" \
    "$CUDA_CRT_INCLUDE/crt/host_config.h" \
    "$CCCL_INCLUDE/nv/target" \
    "$CURAND_INCLUDE/curand_mtgp32_kernel.h" \
    "$CUDA_LIBDEVICE" "$NVJITLINK" "$NVFATBIN"; do
    if [[ ! -e "$path" ]]; then
        printf 'Required CUDA toolchain input is missing: %s\n' "$path" >&2
        exit 2
    fi
done

if ! "$CLANG" --print-targets | grep -Eiq 'nvptx'; then
    printf 'CLANG does not advertise an NVPTX target: %s\n' "$CLANG" >&2
    exit 2
fi

common=(
    "-DCUDA_SDK=$CUDA_SDK"
    "-DCUDA_COMPILER=$CLANG"
    "-DCUDA_LLC=$LLC"
    "-DMACOS_SYSROOT=$MACOS_SYSROOT"
    "-DCUDA_RUNTIME_INCLUDE=$CUDA_RUNTIME_INCLUDE"
    "-DCUDA_CRT_INCLUDE=$CUDA_CRT_INCLUDE"
    "-DCCCL_INCLUDE=$CCCL_INCLUDE"
    "-DCURAND_INCLUDE=$CURAND_INCLUDE"
    "-DCUDA_LIBDEVICE=$CUDA_LIBDEVICE"
    "-DNVJITLINK=$NVJITLINK"
    "-DNVFATBIN=$NVFATBIN"
)

build_out="${BUILD_OUT:-}"
if [[ -z "$build_out" ]]; then
    build_out=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cuda-cmake.XXXXXXXX")
fi
mkdir -p "$build_out"
printf 'CMake build and logs: %s\n' "$build_out"
if "$cmake_bin" -S "$source_dir" \
    -B "$build_out/native-cuda" \
    -DTRY_NATIVE_CMAKE_CUDA=ON \
    "-DCMAKE_CUDA_COMPILER=$CLANG" \
    -DCMAKE_CUDA_ARCHITECTURES=86 \
    "-DCUDAToolkit_ROOT=$CUDA_SDK" "${common[@]}" \
    > "$build_out/native-cmake.log" 2>&1; then
    if "$cmake_bin" --build "$build_out/native-cuda" --verbose \
        > "$build_out/native-cuda-build.log" 2>&1; then
        tail -n 18 "$build_out/native-cuda-build.log"
        file "$build_out/native-cuda/native_cuda_frontend_probe"
        otool -L "$build_out/native-cuda/native_cuda_frontend_probe"
    else
        printf 'Native CMake CUDA target did not build; see the saved build log.\n' >&2
        tail -n 24 "$build_out/native-cuda-build.log" >&2
    fi
else
    grep -F 'Could not find nvcc executable' "$build_out/native-cmake.log"
fi

"$cmake_bin" -S "$source_dir" \
    -B "$build_out/clang-link" "${common[@]}"
"$cmake_bin" --build "$build_out/clang-link" --clean-first --verbose \
    > "$build_out/clang-link-build.log" 2>&1
tail -n 18 "$build_out/clang-link-build.log"
file "$build_out/clang-link/vector_add.cu.o" \
    "$build_out/clang-link/cuda_host_link_probe"
otool -L "$build_out/clang-link/cuda_host_link_probe"

LC_ALL=C nm -uj "$build_out/clang-link/vector_add.cu.o" \
    "$build_out/clang-link/cuda_host_link_probe" \
    | LC_ALL=C awk '/^_+cuda/ { print }' \
    | LC_ALL=C sort -u > "$build_out/runtime-imports.txt"
LC_ALL=C nm -gUj "$CUDA_SDK/bin/libcudart_nvk.dylib" \
    | LC_ALL=C sort -u > "$build_out/runtime-exports.txt"
comm -23 "$build_out/runtime-imports.txt" "$build_out/runtime-exports.txt" \
    > "$build_out/runtime-missing.txt"
if [[ -s "$build_out/runtime-missing.txt" ]]; then
    printf 'CUDA Runtime imports missing from the SDK library:\n' >&2
    cat "$build_out/runtime-missing.txt" >&2
    exit 1
fi
printf 'Resolved CUDA Runtime imports: '
awk 'END { print NR }' "$build_out/runtime-imports.txt"
