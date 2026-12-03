#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
for name in PYTORCH_SOURCE BUILD_OUT C10_BUILD CUDA_SDK CPUINFO_SOURCE FMT_SOURCE \
    CUDA_RUNTIME_INCLUDE CUDA_CRT_INCLUDE CCCL_INCLUDE CUBLAS_INCLUDE CUSPARSE_INCLUDE CUSOLVER_INCLUDE; do
    if [[ -z "${!name:-}" ]]; then
        printf 'Set %s as described in the ATen validation guide\n' "$name" >&2
        exit 1
    fi
done

host_build="${HOST_BUILD:-$BUILD_OUT/host}"
host_cxx="${CXX:-/usr/bin/clang++}"
host_python="${PYTHON:-python3}"
generated="$BUILD_OUT/generated"
kernel_object="$BUILD_OUT/kernel/hardshrink.o"
backward_kernel_object="$BUILD_OUT/kernel/shrink_backward.o"
if [[ ! -f "$kernel_object" || ! -f "$backward_kernel_object" ||
      ! -f "$generated/ATen/RegisterSchema.cpp" ]]; then
    printf 'Run build-kernel.sh before building the host executable\n' >&2
    exit 1
fi
mkdir -p "$host_build/obj" "$host_build/tmp"
export TMPDIR="$host_build/tmp"

flags=(
    -arch x86_64 -std=c++17 -O2 -DNDEBUG -DUSE_CUDA -DAT_PER_OPERATOR_HEADERS
    -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__
    -D__CUDA_NO_HALF2_OPERATORS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__
    -ffunction-sections -fdata-sections -fvisibility=hidden -DFMT_HEADER_ONLY
    -I"$generated" -I"$C10_BUILD" -I"$PYTORCH_SOURCE" -I"$PYTORCH_SOURCE/aten/src"
    -isystem "$CPUINFO_SOURCE/include" -isystem "$FMT_SOURCE/include"
    -isystem "$CUDA_RUNTIME_INCLUDE" -isystem "$CUDA_CRT_INCLUDE" -isystem "$CCCL_INCLUDE"
    -isystem "$CUBLAS_INCLUDE" -isystem "$CUSPARSE_INCLUDE" -isystem "$CUSOLVER_INCLUDE"
)

operator_wrappers=(
    _indices _local_scalar_dense _values as_strided_ contiguous copy_ dequantize_self
    empty_like empty_memory_format empty_strided eq_Tensor expand fill__Scalar hardshrink_out
    hardshrink_backward_grad_input
    is_nonzero q_per_channel_axis q_per_channel_scales q_per_channel_zero_points q_scale
    q_zero_point qscheme resize_ resize_as_ result_type_Scalar select_int set__source_Storage
    set__source_Storage_storage_offset to_dense to_device to_dtype to_dtype_layout zero_
)
selected_ops="$host_build/obj/SelectedOperators.cpp"
registration="$host_build/obj/RegisterHardshrinkCUDA.cpp"
"$host_python" "$script_dir/select-generated-ops.py" "$generated/ATen" \
    "${operator_wrappers[@]}" > "$selected_ops"
"$host_python" "$script_dir/select-generated-ops.py" "$generated/ATen" \
    --cuda-registration hardshrink hardshrink_backward > "$registration"

aten_sources=(
    Context.cpp DeviceAccelerator.cpp EmptyTensor.cpp ExpandUtils.cpp
    MemoryOverlap.cpp NamedTensorUtils.cpp SequenceNumber.cpp TensorIterator.cpp
    core/BackendSelectFallbackKernel.cpp core/Dict.cpp core/Dimname.cpp core/adaption.cpp
    core/Formatting.cpp core/List.cpp core/NamedTensor.cpp core/Tensor.cpp
    core/boxing/KernelFunction.cpp core/custom_class.cpp
    core/dispatch/DispatchKeyExtractor.cpp core/dispatch/Dispatcher.cpp
    core/dispatch/ObservedOperators.cpp core/dispatch/OperatorEntry.cpp
    core/dynamic_type.cpp core/function_schema.cpp core/interned_strings.cpp
    core/ivalue.cpp core/library.cpp core/op_registration/infer_schema.cpp
    core/operator_name.cpp core/register_symbols.cpp core/tensor_type.cpp
    core/type.cpp core/union_type.cpp
    cuda/CUDAContext.cpp cuda/EmptyTensor.cpp
    detail/CUDAHooksInterface.cpp detail/HIPHooksInterface.cpp detail/HPUHooksInterface.cpp
    detail/MPSHooksInterface.cpp detail/MTIAHooksInterface.cpp detail/PrivateUse1HooksInterface.cpp
    detail/XPUHooksInterface.cpp
    native/Activation.cpp native/DispatchStub.cpp native/Resize.cpp native/TypeProperties.cpp
    record_function.cpp
)
frontend_sources=(
    error_report.cpp function_schema_parser.cpp lexer.cpp schema_type_parser.cpp source_range.cpp strtod.cpp
)
objects=()
compile_object() {
    local source="$1"
    local object="$host_build/obj/$2.o"
    "$host_cxx" "${flags[@]}" -c "$source" -o "$object"
    objects+=("$object")
}

for source in "${aten_sources[@]}"; do
    object_name="${source%.cpp}"
    compile_object "$PYTORCH_SOURCE/aten/src/ATen/$source" "aten_${object_name//\//_}"
done
for source in "${frontend_sources[@]}"; do
    compile_object "$PYTORCH_SOURCE/torch/csrc/jit/frontend/$source" "jit_${source%.cpp}"
done
for source in "$selected_ops" "$registration" "$generated/ATen/RegisterSchema.cpp" \
    "$generated/ATen/core/TensorMethods.cpp"; do
    object_name="${source##*/}"
    compile_object "$source" "${object_name%.cpp}"
done

forward_test_object="$host_build/obj/hardshrink_smoke.o"
backward_test_object="$host_build/obj/hardshrink_backward_smoke.o"
"$host_cxx" "${flags[@]}" -c "$script_dir/hardshrink_smoke.cpp" -o "$forward_test_object"
"$host_cxx" "${flags[@]}" -c "$script_dir/hardshrink_backward_smoke.cpp" -o "$backward_test_object"

"$host_cxx" -arch x86_64 -Wl,-undefined,error -Wl,-dead_strip \
    -Wl,-rpath,"$C10_BUILD/c10" -Wl,-rpath,"$C10_BUILD/c10/cuda" \
    -Wl,-rpath,"$C10_BUILD/cpuinfo" -Wl,-rpath,"$CUDA_SDK/bin" \
    "${objects[@]}" "$forward_test_object" "$kernel_object" \
    "$C10_BUILD/c10/cuda/libc10_cuda.dylib" "$C10_BUILD/c10/libc10.dylib" \
    "$C10_BUILD/cpuinfo/libcpuinfo.dylib" \
    "$CUDA_SDK/bin/libcudart_nvk.dylib" "$CUDA_SDK/bin/libcuda_nvk.dylib" \
    -o "$host_build/hardshrink_smoke"

"$host_cxx" -arch x86_64 -Wl,-undefined,error -Wl,-dead_strip \
    -Wl,-rpath,"$C10_BUILD/c10" -Wl,-rpath,"$C10_BUILD/c10/cuda" \
    -Wl,-rpath,"$C10_BUILD/cpuinfo" -Wl,-rpath,"$CUDA_SDK/bin" \
    "${objects[@]}" "$backward_test_object" "$kernel_object" "$backward_kernel_object" \
    "$C10_BUILD/c10/cuda/libc10_cuda.dylib" "$C10_BUILD/c10/libc10.dylib" \
    "$C10_BUILD/cpuinfo/libcpuinfo.dylib" \
    "$CUDA_SDK/bin/libcudart_nvk.dylib" "$CUDA_SDK/bin/libcuda_nvk.dylib" \
    -o "$host_build/hardshrink_backward_smoke"

file "$host_build/hardshrink_smoke"
file "$host_build/hardshrink_backward_smoke"
