#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
SDK_ROOT_CANDIDATE="$(cd -- "$SCRIPT_DIR/../.." && pwd -P)"
REPO_ROOT_CANDIDATE="$(cd -- "$SCRIPT_DIR/../../.." && pwd -P)"

if [[ -x "$SDK_ROOT_CANDIDATE/bin/ptxjit" &&
      -x "$SDK_ROOT_CANDIDATE/bin/make_nvfatbin" ]]; then
    DEFAULT_PTXJIT="$SDK_ROOT_CANDIDATE/bin/ptxjit"
    DEFAULT_MAKE_NVFATBIN="$SDK_ROOT_CANDIDATE/bin/make_nvfatbin"
    DEFAULT_BUILD_PARENT="${TMPDIR:-/tmp}"
elif [[ -x "$REPO_ROOT_CANDIDATE/cuda/build/ptxjit" &&
        -x "$REPO_ROOT_CANDIDATE/cuda/build/make_nvfatbin" ]]; then
    DEFAULT_PTXJIT="$REPO_ROOT_CANDIDATE/cuda/build/ptxjit"
    DEFAULT_MAKE_NVFATBIN="$REPO_ROOT_CANDIDATE/cuda/build/make_nvfatbin"
    DEFAULT_BUILD_PARENT="$REPO_ROOT_CANDIDATE/cuda/build"
else
    DEFAULT_PTXJIT=""
    DEFAULT_MAKE_NVFATBIN=""
    DEFAULT_BUILD_PARENT="${TMPDIR:-/tmp}"
fi

: "${LLAMA_SOURCE_DIR:?set to the llama.cpp 08dc1cea source directory}"
: "${LINUX_SYSROOT:?set to a Debian 12 x86_64 device-pass sysroot}"
: "${CUDA_RUNTIME_INCLUDE:?set to the official CUDA Runtime include directory}"
: "${CUDA_CRT_INCLUDE:?set to the official CUDA CRT include directory}"
: "${CCCL_INCLUDE:?set to the official CUDA CCCL include directory}"
: "${CUBLAS_INCLUDE:?set to the official CUDA cuBLAS include directory}"
: "${CURAND_INCLUDE:?set to the official CUDA cuRAND include directory}"
: "${CUDA_LIBDEVICE:?set to the official libdevice.10.bc}"
: "${CLANG:?set to an LLVM Clang executable}"
: "${LLC:?set to an LLVM llc executable with NVPTX support}"
: "${NVJITLINK:?set to official libnvJitLink.so.12}"
: "${NVFATBIN:?set to official libnvfatbin.so.12}"

PTXJIT="${PTXJIT:-$DEFAULT_PTXJIT}"
MAKE_NVFATBIN="${MAKE_NVFATBIN:-$DEFAULT_MAKE_NVFATBIN}"
SOURCE="$LLAMA_SOURCE_DIR/ggml/src/ggml-cuda/scale.cu"
UPSTREAM_COMMIT="08dc1cea9e96f2f6fab5ba0dcb29d5f2b802090d"

: "${PTXJIT:?set PTXJIT or provide SDK/bin/ptxjit or cuda/build/ptxjit}"
: "${MAKE_NVFATBIN:?set MAKE_NVFATBIN or provide SDK/bin/make_nvfatbin or cuda/build/make_nvfatbin}"

if [[ -z "${BUILD_OUT:-}" ]]; then
    BUILD_OUT="$(mktemp -d "$DEFAULT_BUILD_PARENT/llama-scale-release-opt.XXXXXX")"
fi

sha256_file() {
    if command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | awk '{print $1}'
    else
        sha256sum "$1" | awk '{print $1}'
    fi
}

check_source_hash() {
    local relative_path="$1" expected="$2" actual
    actual="$(sha256_file "$LLAMA_SOURCE_DIR/$relative_path")"
    [[ "$actual" == "$expected" ]] || {
        printf 'source hash mismatch: %s (expected %s, got %s)\n' \
            "$relative_path" "$expected" "$actual" >&2
        exit 3
    }
}

for path in "$SOURCE" "$LINUX_SYSROOT/usr/include/c++/12" \
    "$LINUX_SYSROOT/usr/include/x86_64-linux-gnu/c++/12" \
    "$LINUX_SYSROOT/usr/include/c++/12/backward" \
    "$LINUX_SYSROOT/usr/include/x86_64-linux-gnu" \
    "$CUDA_RUNTIME_INCLUDE/cuda_runtime.h" "$CUDA_CRT_INCLUDE/crt/host_config.h" \
    "$CCCL_INCLUDE/nv/target" "$CUBLAS_INCLUDE/cublasLt.h" \
    "$CURAND_INCLUDE/curand_mtgp32_kernel.h" "$CUDA_LIBDEVICE" \
    "$NVJITLINK" "$NVFATBIN" "$PTXJIT" "$MAKE_NVFATBIN"; do
    [[ -e "$path" ]] || { printf 'missing dependency: %s\n' "$path" >&2; exit 2; }
done

# These hashes are from the codeload archive for the pinned upstream commit.
check_source_hash ggml/src/ggml-cuda/scale.cu d4cf5ccc474aea81de7f7b3202c73c8560f472076da9b6d4936a29cd3fdd3273
check_source_hash ggml/src/ggml-cuda/scale.cuh 7b7c8e4eaeba76d297739b3757f775b9f011568cf40f4f2cc242e8aeb6f4ff5c
check_source_hash ggml/src/ggml-cuda/common.cuh f6dba891a7126a071ed1d8c94a58c248ab4c5f621692e0cf8c97ccf5640444d9
check_source_hash ggml/src/ggml-cuda/convert.cuh 814918b9a20109b635aa8477119fb20483b941288d2d757f7ee527dbc96c9dd5
check_source_hash ggml/src/ggml-cuda/vendors/cuda.h a61fedd72c3cf0d027a1a2836dc5b936e02e954dc8ced7d2cfad47c9e611ec52
check_source_hash ggml/src/ggml-impl.h 7848bb1c7061994cf44ca7f87132f10ed0c0b8e060ce06c70e082ee11f215d4e
check_source_hash ggml/src/ggml-common.h 0061131b615c5721fc88a78feeb22c1f8c450f1c2646a317d80796a653bf595c
check_source_hash ggml/include/ggml.h 115de251eb57d796ae73dd7f7bb1ab6551b8002dafc40a74bad1eab33c4f56fc
check_source_hash ggml/include/ggml-cuda.h 9cbfcea49f6da4d07f41dc22fa8dbf870825faaa2a68e34e65fe30ea6c41e042

mkdir -p "$BUILD_OUT"
exec > >(tee "$BUILD_OUT/build.log") 2>&1

printf 'Upstream llama.cpp commit: %s\nSource: %s\n' "$UPSTREAM_COMMIT" "$SOURCE"
printf 'Pinned source hashes: PASS\n'
printf '\nClang:\n'
"$CLANG" --version | head -3
printf '\nllc:\n'
"$LLC" --version | head -4
printf '\nDevice-pass sysroot: %s\n' "$LINUX_SYSROOT"
printf 'CUDA runtime headers: %s\nCUDA CRT: %s\nCCCL: %s\ncuBLAS: %s\ncuRAND: %s\nlibdevice: %s\n' \
    "$CUDA_RUNTIME_INCLUDE" "$CUDA_CRT_INCLUDE" "$CCCL_INCLUDE" \
    "$CUBLAS_INCLUDE" "$CURAND_INCLUDE" "$CUDA_LIBDEVICE"

cat > "$BUILD_OUT/scale-device-prelude.h" <<'EOF'
#undef __noinline__
extern "C" cudaError_t CUDARTAPI cudaConfigureCall(dim3 grid, dim3 block, size_t shared_memory_bytes, cudaStream_t stream);
EOF
cat > "$BUILD_OUT/scale-host-prelude.h" <<'EOF'
extern "C" cudaError_t CUDARTAPI cudaConfigureCall(dim3 grid, dim3 block, size_t shared_memory_bytes, cudaStream_t stream);
EOF

printf '\nCompile original CUDA source to sm_86 LLVM IR (-O2):\n'
"$CLANG" \
    --target=x86_64-unknown-linux-gnu \
    --sysroot="$LINUX_SYSROOT" \
    -nostdinc++ \
    -isystem "$LINUX_SYSROOT/usr/include/c++/12" \
    -isystem "$LINUX_SYSROOT/usr/include/x86_64-linux-gnu/c++/12" \
    -isystem "$LINUX_SYSROOT/usr/include/c++/12/backward" \
    -isystem "$LINUX_SYSROOT/usr/include/x86_64-linux-gnu" \
    --cuda-device-only --cuda-gpu-arch=sm_86 \
    -nocudainc -nocudalib \
    -include __clang_cuda_runtime_wrapper.h \
    -include "$BUILD_OUT/scale-device-prelude.h" \
    -Xclang -mlink-builtin-bitcode -Xclang "$CUDA_LIBDEVICE" \
    -std=c++17 -O2 \
    -I"$CUDA_RUNTIME_INCLUDE" -I"$CUDA_CRT_INCLUDE" -I"$CCCL_INCLUDE" \
    -I"$CUBLAS_INCLUDE" -I"$CURAND_INCLUDE" \
    -I"$LLAMA_SOURCE_DIR/ggml/include" \
    -I"$LLAMA_SOURCE_DIR/ggml/src" \
    -I"$LLAMA_SOURCE_DIR/ggml/src/ggml-cuda" \
    -S -emit-llvm "$SOURCE" -o "$BUILD_OUT/scale.device.ll"

printf '\nLower LLVM IR to optimized sm_86 PTX:\n'
"$LLC" -march=nvptx64 -mcpu=sm_86 -mattr=+ptx70 -O=2 \
    -o "$BUILD_OUT/scale.sm_86.ptx" "$BUILD_OUT/scale.device.ll"
grep -Fqx '.target sm_86' "$BUILD_OUT/scale.sm_86.ptx"
grep -F '_ZL9scale_f32IfEv' "$BUILD_OUT/scale.sm_86.ptx" >/dev/null
grep -F '_ZL9scale_f32I13__nv_bfloat16Ev' "$BUILD_OUT/scale.sm_86.ptx" >/dev/null

printf '\nLink cubin with NVIDIA nvJitLink:\n'
"$PTXJIT" "$NVJITLINK" "$BUILD_OUT/scale.sm_86.ptx" "$BUILD_OUT/scale.sm_86.cubin"

printf '\nPackage cubin with NVIDIA nvFatbin:\n'
"$MAKE_NVFATBIN" "$NVFATBIN" "$BUILD_OUT/scale.sm_86.cubin" "$BUILD_OUT/scale.fatbin" ggml_scale_probe

printf '\nCompile original Mac host wrapper with embedded fatbin (-O2):\n'
# NVIDIA's x86 CUDA host header rejects libc++ unless this documented header
# guard override is set. This only enables compiling the host object; it does
# not imply NVIDIA supports CUDA on macOS.
"$CLANG" \
    --cuda-host-only --cuda-gpu-arch=sm_86 \
    -nocudainc -nocudalib \
    -include __clang_cuda_runtime_wrapper.h \
    -include "$BUILD_OUT/scale-host-prelude.h" \
    -D_ALLOW_UNSUPPORTED_LIBCPP \
    -std=c++17 -O2 \
    -I"$CUDA_RUNTIME_INCLUDE" -I"$CUDA_CRT_INCLUDE" -I"$CCCL_INCLUDE" \
    -I"$CUBLAS_INCLUDE" -I"$CURAND_INCLUDE" \
    -I"$LLAMA_SOURCE_DIR/ggml/include" \
    -I"$LLAMA_SOURCE_DIR/ggml/src" \
    -I"$LLAMA_SOURCE_DIR/ggml/src/ggml-cuda" \
    -Xclang -fcuda-include-gpubinary -Xclang "$BUILD_OUT/scale.fatbin" \
    -c "$SOURCE" -o "$BUILD_OUT/scale.host.fatbin.o"

nm -gU "$BUILD_OUT/scale.host.fatbin.o" | grep -F 'ggml_cuda_op_scale' >/dev/null
nm -u "$BUILD_OUT/scale.host.fatbin.o" | grep -F 'cudaRegisterFatBinary' >/dev/null
nm -u "$BUILD_OUT/scale.host.fatbin.o" | grep -F 'cudaRegisterFunction' >/dev/null
strings "$BUILD_OUT/scale.host.fatbin.o" | grep -F '_ZL9scale_f32IfEv' >/dev/null
strings "$BUILD_OUT/scale.host.fatbin.o" | grep -F '_ZL9scale_f32I13__nv_bfloat16Ev' >/dev/null

printf '\nOutput file types and SHA-256:\n'
file "$BUILD_OUT/scale.sm_86.ptx" "$BUILD_OUT/scale.sm_86.cubin" \
    "$BUILD_OUT/scale.fatbin" "$BUILD_OUT/scale.host.fatbin.o"
for output_file in "$BUILD_OUT/scale.sm_86.ptx" "$BUILD_OUT/scale.sm_86.cubin" \
    "$BUILD_OUT/scale.fatbin" "$BUILD_OUT/scale.host.fatbin.o"; do
    printf '%s  %s\n' "$(sha256_file "$output_file")" "$output_file"
done
printf '\nHost wrapper and runtime registrations:\n'
nm -gU "$BUILD_OUT/scale.host.fatbin.o" | grep -F 'ggml_cuda_op_scale'
nm -u "$BUILD_OUT/scale.host.fatbin.o" | grep -E 'cuda(RegisterFatBinary|RegisterFunction|UnregisterFatBinary|ConfigureCall|SetupArgument|LaunchKernelExC|Launch)$'
