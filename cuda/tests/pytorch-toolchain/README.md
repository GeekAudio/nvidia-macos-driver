# PyTorch Darwin CUDA toolchain probe

This small harness tests the actual CUDA compiler integration gates for the
pinned PyTorch 2.8.0 build:

1. `TRY_NATIVE_CMAKE_CUDA=ON` asks CMake 4.5.1 to enable CUDA with the actual
   LLVM Clang executable and NVK SDK root. It does not provide an `nvcc` shim or
   override CMake's compiler identity. If configuration passes, this branch
   defines a normal CUDA-language executable target that compiles and links
   the `.cu` source.
2. The default build invokes the SDK's `compile-cu-object` from a CMake custom
   command. It compiles an upstream-style CUDA kernel and Darwin host stub into
   a Mach-O object, then links that object and the SDK Runtime into an
   executable with undefined symbols treated as errors. The executable is a
   513-element vector-add Runtime smoke. The script builds it for a separate
   GPU run.

## Inputs

Use an installed NVK CUDA SDK with `bin/compile-cu-object` and
`bin/libcudart_nvk.dylib`, LLVM 21 Clang/`llc` with NVPTX backends, an Xcode
macOS SDK, and the official CUDA 12.9 Runtime, CRT, CCCL, cuRAND and NVVM
inputs already used by the ATen kernel harness. The executable-only compile
path uses `CUDA_LIBDEVICE`, `NVJITLINK` and `NVFATBIN` from those inputs.

Set these variables to the installed SDK, LLVM 21 Clang/`llc`, Xcode SDK and
matching CUDA 12.9 Runtime/CRT/CCCL/cuRAND/NVVM inputs. For the header
variables, use the official packages rather than the SDK's compact public
include directory.

```sh
export CMAKE_BIN=/path/to/cmake
export CUDA_SDK=/path/to/installed/nvk-cuda-sdk
export CLANG=/path/to/llvm/bin/clang
export LLC=/path/to/llvm/bin/llc
export MACOS_SYSROOT="$(xcrun --sdk macosx --show-sdk-path)"
export CUDA_RUNTIME_INCLUDE=/path/to/official/cuda-runtime/include
export CUDA_CRT_INCLUDE=/path/to/official/cuda-crt/include
export CCCL_INCLUDE=/path/to/official/cccl/include
export CURAND_INCLUDE=/path/to/official/curand/include
export CUDA_LIBDEVICE=/path/to/libdevice.10.bc
export NVJITLINK=/path/to/libnvJitLink.so.12
export NVFATBIN=/path/to/libnvfatbin.so.12
bash cuda/tests/pytorch-toolchain/run-probe.sh
```

`CMAKE_BIN` may be omitted when CMake 4.5.1 is on `PATH`. The script writes
logs and generated Mach-O files into an ignored scratch directory; set
`BUILD_OUT` to choose another location.

With the NVK renderer and GPU available, run `cuda_host_link_probe` from
the generated `clang-link` directory. It allocates, copies and adds two
vectors on the GPU before comparing the result with the host reference.
The native CUDA configure log documents the remaining CMake-language gate.

## Pinned upstream discovery path

The v2.8.0 PyTorch source calls `find_package(CUDA)` before
`enable_language(CUDA)` in `cmake/public/cuda.cmake`. Reproducing that check
with `CUDA_TOOLKIT_ROOT_DIR` set to the installed SDK reports missing
`CUDA_NVCC_EXECUTABLE`, `CUDA_INCLUDE_DIRS` and `CUDA_CUDART_LIBRARY`.
FindCUDA searches for `nvcc`, `device_functions.h` beneath the toolkit's
`include/`, and a library named `cudart` beneath `lib`/`lib64`. The SDK instead
exposes `compile-cu-object`, takes the full official CUDA header set from
separate Runtime/CRT/CCCL directories, and ships `bin/libcudart_nvk.dylib`.
Supplying the official include root and actual Runtime dylib makes
`CUDA_NVCC_EXECUTABLE` the only remaining missing variable, confirming that
the discovery module itself still requires the absent compiler executable.

After that legacy lookup is adapted, CMake 4.5.1 still searches for `nvcc` for
all non-NVIDIA CUDA compiler IDs, including Clang, and invokes it to determine
toolkit/version roots. This means a Darwin integration needs a real CMake
toolkit-discovery path for this Clang-based SDK, plus explicit mappings for its
Mach-O Runtime and Driver libraries. Simply naming Clang as CMake's CUDA
compiler does not pass that discovery gate.

There is one subsequent PyTorch check to account for: `cuda.cmake` compares
`CMAKE_CUDA_COMPILER_VERSION` directly with `CUDAToolkit_VERSION`. With the
real Clang compiler those are different version domains (Clang 21.1.8 versus
CUDA 12.9), so a Darwin adaptation must compare the CUDA toolkit version
reported by discovery rather than treating Clang's compiler version as the
CUDA release.

## Build and RTX 3080 result

On x86_64 Darwin with LLVM Clang 21.1.8, NVPTX `sm_86`, CUDA 12.9 headers,
and CMake 4.5.1:

- The native `enable_language(CUDA)` attempt stops at CMake's toolkit finder:
  `Could not find nvcc executable in path specified by CUDAToolkit_ROOT`.
- The custom-command CMake target succeeds. `compile-cu-object` emits a
  Mach-O x86_64 object and an `sm_86` cubin; its verifier matches one host
  registration to one PTX entry and cubin text section.
- The CMake host executable links with `-undefined,error` against
  `libcudart_nvk.dylib`. All 12 CUDA Runtime imports from the kernel object and
  host smoke are exported by that library.
- The RTX 3080 run loaded the candidate SDK Runtime and matched all 513 elements.

Sources: [PyTorch v2.8.0 CUDA setup](https://github.com/pytorch/pytorch/blob/v2.8.0/cmake/public/cuda.cmake),
[CMake 4.5.1 CUDA toolkit discovery](https://github.com/Kitware/CMake/blob/v4.5.1/Modules/Internal/CMakeCUDAFindToolkit.cmake),
[CMake Clang compiler version detection](https://github.com/Kitware/CMake/blob/v4.5.1/Modules/Compiler/Clang-DetermineCompilerInternal.cmake),
[CMake CUDA compiler selection](https://cmake.org/cmake/help/v4.5/variable/CMAKE_CUDA_COMPILER.html).
