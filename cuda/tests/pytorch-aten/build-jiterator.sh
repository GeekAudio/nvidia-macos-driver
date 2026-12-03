#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
for name in PYTORCH_SOURCE BUILD_OUT C10_BUILD CUDA_SDK CPUINFO_SOURCE FMT_SOURCE \
    CUDA_RUNTIME_INCLUDE CUDA_CRT_INCLUDE CCCL_INCLUDE CUBLAS_INCLUDE CUSPARSE_INCLUDE \
    CUSOLVER_INCLUDE NVRTC_INCLUDE; do
    if [[ -z "${!name:-}" ]]; then
        printf 'Set %s as described in the ATen validation guide\n' "$name" >&2
        exit 1
    fi
done

aten="$PYTORCH_SOURCE/aten/src/ATen"
generated="$BUILD_OUT/generated"
host_build="${HOST_BUILD:-$BUILD_OUT/host}"
out="$BUILD_OUT/jiterator"
if [[ ! -f "$host_build/obj/SelectedOperators.o" || ! -f "$host_build/obj/RegisterSchema.o" ]]; then
    printf 'Run build-kernel.sh and build-host-slice.sh before building Jiterator\n' >&2
    exit 1
fi
mkdir -p "$out"

patch -s -o "$out/LazyNVRTC.cpp" "$aten/cuda/detail/LazyNVRTC.cpp" "$script_dir/lazy-nvrtc-darwin.patch"
host_cxx="${CXX:-/usr/bin/clang++}"
host_python="${PYTHON:-python3}"
flags=(
    -std=c++17 -O2 -DNDEBUG -DUSE_CUDA -DAT_PER_OPERATOR_HEADERS
    -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__
    -D__CUDA_NO_HALF2_OPERATORS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__
    -ffunction-sections -fdata-sections -fvisibility=hidden -DFMT_HEADER_ONLY
    -I"$generated" -I"$C10_BUILD" -I"$PYTORCH_SOURCE" -I"$PYTORCH_SOURCE/aten/src"
    -isystem "$CPUINFO_SOURCE/include" -isystem "$FMT_SOURCE/include"
    -isystem "$CUBLAS_INCLUDE" -isystem "$CUSPARSE_INCLUDE" -isystem "$CUSOLVER_INCLUDE"
    -isystem "$NVRTC_INCLUDE"
)
"$CUDA_SDK/bin/compile-cu-object" "${flags[@]}" -c "$aten/cuda/jiterator.cu" -o "$out/jiterator.o"
flags+=(-isystem "$CUDA_RUNTIME_INCLUDE" -isystem "$CUDA_CRT_INCLUDE" -isystem "$CCCL_INCLUDE")

"$host_python" "$script_dir/select-generated-ops.py" "$generated/ATen" \
    --cuda-registration empty empty_strided > "$out/RegisterJiteratorCUDA.cpp"
"$host_python" "$script_dir/select-generated-ops.py" "$generated/ATen" \
    empty_names > "$out/SelectedJiteratorOperators.cpp"
objects=("$out/jiterator.o")
for source in "$aten/DynamicLibrary.cpp" "$aten/native/cuda/jit_utils.cpp" \
    "$aten/cuda/llvm_basic.cpp" "$aten/cuda/llvm_complex.cpp" \
    "$out/LazyNVRTC.cpp" "$out/RegisterJiteratorCUDA.cpp" "$out/SelectedJiteratorOperators.cpp" \
    "$generated/ATen/RegisterBackendSelect.cpp" "$script_dir/jiterator_smoke.cpp"; do
    name="${source##*/}"
    object="$out/${name%.cpp}.o"
    "$host_cxx" -arch x86_64 "${flags[@]}" -c "$source" -o "$object"
    objects+=("$object")
done
for object in "$host_build/obj/"*.o; do
    case "${object##*/}" in
        hardshrink*|RegisterHardshrinkCUDA.o|aten_native_Activation.o) ;;
        *) objects+=("$object") ;;
    esac
done

"$host_cxx" -arch x86_64 -Wl,-undefined,error -Wl,-dead_strip \
    -Wl,-rpath,"$CUDA_SDK/bin" -Wl,-rpath,"$C10_BUILD/c10" \
    -Wl,-rpath,"$C10_BUILD/c10/cuda" -Wl,-rpath,"$C10_BUILD/cpuinfo" \
    "${objects[@]}" \
    "$C10_BUILD/c10/cuda/libc10_cuda.dylib" "$C10_BUILD/c10/libc10.dylib" \
    "$C10_BUILD/cpuinfo/libcpuinfo.dylib" "$CUDA_SDK/bin/libcudart_nvk.dylib" \
    "$CUDA_SDK/bin/libcuda_nvk.dylib" -o "$out/jiterator_smoke"
file "$out/jiterator_smoke"
