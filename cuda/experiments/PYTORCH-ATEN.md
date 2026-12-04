# PyTorch 2.8 ATen CUDA Hardshrink validation

[简体中文](PYTORCH-ATEN.zh-CN.md)

Archived experiment. Commands in this record that use fixture-relative paths run from [the original fixture directory](../tests/pytorch-aten/).

This harness uses the unmodified PyTorch v2.8.0 CUDA implementations of
`hardshrink` and its backward operator, from commit
`ba56102387ef21a3b04b357e5b183d48f0afefc7`. The installed NVK SDK compiles
the translation units into x86-64 Mach-O objects with the matching NVIDIA
`sm_86` image embedded. The build checks source SHA-256 values, the
correspondence between host CUDA registration, PTX and cubin, and the compiled
objects' CUDA Runtime imports against the selected SDK.
[Upstream implementation](https://github.com/pytorch/pytorch/blob/ba56102387ef21a3b04b357e5b183d48f0afefc7/aten/src/ATen/native/cuda/ActivationHardshrinkKernel.cu)
[Backward implementation](https://github.com/pytorch/pytorch/blob/ba56102387ef21a3b04b357e5b183d48f0afefc7/aten/src/ATen/native/cuda/ActivationSoftshrinkKernel.cu)

## Build

Use absolute paths for the build inputs and a versioned `CUDA_SDK` with
`bin/compile-cu-object`. Build the sibling
[C10 target](PYTORCH-C10.md) with that same SDK and CUDA Runtime,
CRT and CCCL headers. Point `C10_BUILD` at that target's build directory.
Keep a PyTorch v2.8.0 source tree for `PYTORCH_SOURCE`. C10 can use a separate
copy with the C10 Darwin patch applied. Set `BUILD_OUT` to a writable scratch
directory such as `cuda/build/pytorch-aten`.

Use Python 3.12 with PyYAML and `typing_extensions` for `torchgen`. Point
`PYTHON` at that interpreter if it differs from `python3`. `torchgen` generates
headers and registration sources under `BUILD_OUT/generated`.

Follow `"$CUDA_SDK/bin/compile-cu-object" --help` for the LLVM Clang and `llc`
with NVPTX support, Xcode SDK, CUDA 12.9 Runtime/CRT/CCCL/cuRAND headers,
`libdevice.10.bc`, nvJitLink and nvFatbin. Set `CUBLAS_INCLUDE`,
`CUSPARSE_INCLUDE` and `CUSOLVER_INCLUDE` to the official vendor header
directories. The ATen CUDA context header imports these declarations.

```sh
bash cuda/tests/pytorch-aten/build-kernel.sh
```

The outputs in `BUILD_OUT/kernel` include `hardshrink.o`,
`shrink_backward.o`, `hardshrink/` and `shrink_backward/` image directories,
and `runtime-imports.txt`. Each image directory keeps its own `device.ptx` and
`device.sm_86.cubin`. The compiler needs the same half-precision preprocessor
flags as PyTorch's CUDA build to avoid ambiguous `c10::Half` comparisons with
the official CUDA headers.

## Run the public ATen operation

Keep the environment from the kernel build. Set `CPUINFO_SOURCE` and
`FMT_SOURCE` to the same pinned sources used by the C10 build. The host
script compiles the upstream ATen sources, schema and selected CUDA
registration from torchgen, then strictly links them with the kernel object
and SDK libraries.

```sh
bash cuda/tests/pytorch-aten/build-host-slice.sh
"${HOST_BUILD:-$BUILD_OUT/host}/hardshrink_smoke"
"${HOST_BUILD:-$BUILD_OUT/host}/hardshrink_backward_smoke"
```

The C++ executable wraps preallocated CUDA storage as ATen tensors and calls
the public `at::hardshrink_out` entry in inference mode. PyTorch's dispatcher
resolves `aten::hardshrink.out` to the generated CUDA registration, which uses
the upstream `Activation.cpp` implementation, `TensorIterator` and CUDA kernel.
The executable checks every output against the CPU reference and checks the
prefix, suffix and stride gaps in the allocation. The tested form uses a
provided output tensor. The allocating form, autograd and the Python bindings
remain to be verified.

`hardshrink_backward_smoke` calls the public C++
`at::hardshrink_backward_out` API, which dispatches through the generated CUDA
registration and upstream `shrink_backward_stub`. It checks an existing output
tensor for contiguous and stride-2 FP32 inputs, threshold edges, NaN and infinity
values, and untouched storage guards. This validates the backward-out operator
only: it does not invoke PyTorch autograd or validate backward graph construction.
The separately allocating backward overload and Python bindings remain to be
verified.

## Check the device image through the Driver API

This control checks the FP32 kernel with the compiler-emitted launch ABI.
It uses one 128-thread block and 129 input values spanning both thresholds.

```sh
clang -arch x86_64 -std=c11 -I"$CUDA_RUNTIME_INCLUDE" -I"$CUDA_CRT_INCLUDE" \
    cuda/tests/pytorch-aten/device_image_probe.c \
    "$CUDA_SDK/bin/libcuda_nvk.dylib" -Wl,-rpath,"$CUDA_SDK/bin" \
    -o "$BUILD_OUT/device_image_probe"
entry=$(awk '/^\.visible \.entry.*vectorized_elementwise_kernelILi4E.*EUlfE/ {
    sub(/\(.*/, "", $3); print $3; exit
}' "$BUILD_OUT/kernel/hardshrink/device.ptx")
test -n "$entry"
"$BUILD_OUT/device_image_probe" "$BUILD_OUT/kernel/hardshrink/device.sm_86.cubin" "$entry"
```

## Results on the RTX 3080

The versioned SDK and LLVM 21.1.8 compiled both upstream CUDA kernels. The
forward object had 28 host registration names matched to PTX entries and cubin
text sections; the backward object had 56. The SDK provided all seven CUDA
Runtime imports used by these objects. The public `at::hardshrink_out` and
`at::hardshrink_backward_out` smokes passed in FP32 on the RTX 3080 with 1,025
contiguous values and 129 values at stride 2. All guard slots retained their
sentinels. The backward smoke covers the public backward-out operator, not
autograd. The Driver API control matched all 129 reference values. The rebuilt
C10 control matched 258 guarded results, including native allocator and CUDA
Graph replay as described by the C10 harness.

## Validate ATen Jiterator

After building the host slice, set `NVRTC_INCLUDE` to the matching NVIDIA
NVRTC header directory. Install the matching vendor compiler and builtins
with the SDK's `bin/cache-nvrtc`. Build and run the validation with the
same C10 and SDK inputs:

```sh
bash cuda/tests/pytorch-aten/build-jiterator.sh
"${PYTHON:-python3}" cuda/tests/pytorch-aten/verify-jiterator.py \
  "$BUILD_OUT/jiterator/jiterator_smoke"
```

The build uses PyTorch's `CompileAndLaunchKernel`, TensorIterator, code
generator, CUDA tensor allocator and generated allocation registrations.
The Darwin patch selects the SDK's Mach-O Driver and NVRTC libraries in
LazyNVRTC. The test provides the CUDA hooks needed by this slice.

A cold process compiles contiguous, pitched and multi-output programs to
`sm_86` cubins. The RTX 3080 run checks 1,055 contiguous values and 133
pitched values with a broadcast row over two passes, then two outputs of
137 values. A second process checks the same results and verifies that all
three files in the isolated cache retain their contents and modification
times. The inputs and pitch guards are checked after execution.

## Full PyTorch build and integration gaps

Unmodified PyTorch CMake CUDA discovery fails even with
`CUDA_TOOLKIT_ROOT_DIR` set to the versioned SDK. It reports missing
`CUDA_NVCC_EXECUTABLE`, `CUDA_INCLUDE_DIRS` and `CUDA_CUDART_LIBRARY`.
The toolchain used here compiles individual CUDA translation units and uses
the SDK's Mach-O runtime libraries.

To reproduce stock discovery, place this `CMakeLists.txt` in an empty scratch
directory and run CMake with `-DPYTORCH_SOURCE="$PYTORCH_SOURCE"` and
`-DCUDA_TOOLKIT_ROOT_DIR="$CUDA_SDK"`.

```cmake
cmake_minimum_required(VERSION 3.27)
project(pytorch_cuda_discovery LANGUAGES CXX)
set(CAFFE2_USE_CUDA ON)
include("${PYTORCH_SOURCE}/cmake/public/cuda.cmake")
if(NOT CAFFE2_USE_CUDA)
    message(FATAL_ERROR "PyTorch disabled CUDA discovery")
endif()
```

In stock ATen, `LazyNVRTC.cpp` looks for `libcuda.so.1` and `libnvrtc.so.12`
on this platform. The SDK provides Mach-O `libcuda_nvk.dylib` and
`libnvrtc_nvk.dylib`. The Jiterator slice above verifies the Darwin lookup and the CUDA client
path through C10. A cuDNN-enabled CUDAHooks build and the Python Jiterator
binding still require full PyTorch build and runtime validation.

The sibling C10 harness also validates `expandable_segments:True` on the
RTX 3080 with the SDK's sparse virtual memory implementation.
[C10 allocator test](PYTORCH-C10.md)
