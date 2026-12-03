# PyTorch 2.8 ATen CUDA Hardshrink validation

This harness uses the unmodified PyTorch v2.8.0 CUDA implementation of
`hardshrink`, from commit `ba56102387ef21a3b04b357e5b183d48f0afefc7`.
The installed NVK SDK compiles the translation unit into an x86-64 Mach-O
object with the matching NVIDIA `sm_86` image embedded. The build checks the
source SHA-256, the correspondence between host CUDA registration, PTX and
cubin, and the compiled object's CUDA Runtime imports against the selected SDK.
[Upstream implementation](https://github.com/pytorch/pytorch/blob/ba56102387ef21a3b04b357e5b183d48f0afefc7/aten/src/ATen/native/cuda/ActivationHardshrinkKernel.cu)

## Build

Use absolute paths for the build inputs and a versioned `CUDA_SDK` with
`bin/compile-cu-object`. Build the sibling
[C10 target](../pytorch-c10/README.md) with that same SDK and CUDA Runtime,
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

The outputs in `BUILD_OUT/kernel` include `hardshrink.o`, `device.ptx`,
`device.sm_86.cubin` and `runtime-imports.txt`. The compiler needs the same
half-precision preprocessor flags as PyTorch's CUDA build to avoid ambiguous
`c10::Half` comparisons with the official CUDA headers.

## Run the public ATen operation

Keep the environment from the kernel build. Set `CPUINFO_SOURCE` and
`FMT_SOURCE` to the same pinned sources used by the C10 build. The host
script compiles the upstream ATen sources, schema and selected CUDA
registration from torchgen, then strictly links them with the kernel object
and SDK libraries.

```sh
bash cuda/tests/pytorch-aten/build-host-slice.sh
"${HOST_BUILD:-$BUILD_OUT/host}/hardshrink_smoke"
```

The C++ executable wraps preallocated CUDA storage as ATen tensors and calls
the public `at::hardshrink_out` entry in inference mode. PyTorch's dispatcher
resolves `aten::hardshrink.out` to the generated CUDA registration, which uses
the upstream `Activation.cpp` implementation, `TensorIterator` and CUDA kernel.
The executable checks every output against the CPU reference and checks the
prefix, suffix and stride gaps in the allocation. The tested form uses a
provided output tensor. The allocating form, autograd and the Python bindings
remain to be verified.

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
}' "$BUILD_OUT/kernel/device.ptx")
test -n "$entry"
"$BUILD_OUT/device_image_probe" "$BUILD_OUT/kernel/device.sm_86.cubin" "$entry"
```

## Results on the RTX 3080

The versioned SDK built from `785732d0dcdfdb43362ba116f36002ad3b97dfa5` and
LLVM 21.1.8 compiled the kernel twice. All 28 host registration names matched
PTX entries and cubin text sections. The SDK provided all seven CUDA Runtime
imports used by the object. The public `at::hardshrink_out` smoke passed in
FP32 on the RTX 3080 with 1,025 contiguous values and 129 values at stride 2.
All guard slots retained their sentinels. The Driver API control matched all
129 reference values. The rebuilt C10 control matched 258 guarded results,
including native allocator and CUDA Graph replay as described by the C10
harness.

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
`libnvrtc_nvk.dylib`. Standard CUDAHooks device-guard and Jiterator use need
Darwin library selection. A cuDNN-enabled `CUDAHooks::showConfig()` also
imports `cudnnGetCudartVersion`, which is missing from the tested SDK.
The FP32 `hardshrink_out` test uses the SDK directly through C10.

The Darwin C10 configuration uses the standard caching allocator without
expandable segments. Enabling that separate upstream allocator mode would
require Driver VMM exports such as `cuMemAddressReserve`, `cuMemCreate`,
`cuMemMap` and `cuMemSetAccess`.
