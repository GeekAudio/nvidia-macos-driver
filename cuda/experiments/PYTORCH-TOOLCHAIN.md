# PyTorch Darwin CUDA toolchain probe

[简体中文](PYTORCH-TOOLCHAIN.zh-CN.md)

Archived experiment. Commands in this record that use fixture-relative paths run from [the original fixture directory](../tests/pytorch-toolchain/).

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
bash ./tests/pytorch-toolchain/run-probe.sh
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

## Configure the native PyTorch CUDA targets

Use a disposable copy of CMake 4.5.1 and a recursive checkout of PyTorch
v2.8.0. Set `CMAKE_MODULE_ROOT` to the directory in the copied CMake
installation that contains `Modules/`. `PYTORCH_SOURCE` is the checkout,
and `BUILD_OUT` is a writable scratch directory. The original CMake check
above still applies to the stock installation.

From the unpacked SDK, apply the CMake and PyTorch Darwin CUDA patches, the
CUTLASS submodule's libc++ compatibility patch, and stage official headers and
libdevice. The CUTLASS patch targets the v2.8.0 submodule commit
`ad7b2f5e84fcfa124cb02b91d5bd26d238c0459e`; it uses `size_t` consistently for
workspace output references and moves a proxy-reference trait out of
`std::is_reference`. Pass one include directory per `--include` option.

For an NVK build targeting only Ampere `sm_86`, also apply
`pytorch-v2.8.0-nvk-sm86-only.patch`, set `TORCH_CUDA_ARCH_LIST=8.6`, and
configure with `-DTORCH_NVK_CUDA_SM86_ONLY=ON`. This keeps PyTorch's existing
unsupported-device branches for the SM89/SM90-only CUTLASS kernels. The
default is off, so generic CUDA and Hopper builds retain their upstream
per-file architecture flags. In this opt-in build, the reduction path also
keeps its maximum-thread launch bound while dropping only the minimum-blocks
per-SM hint, and forces the `ReduceOp` device-helper chain inline. This avoids
the NVJITLINK PTX register-cap failures from out-of-line helper functions;
normal CUDA and Hopper builds retain the upstream hint and inlining behavior.
CMake passes this opt-in define to CUDA-language translation units only, so
host CXX compile commands keep their existing flags.

```sh
probe_dir="$PWD/tests/pytorch-toolchain"
git -C "$CMAKE_MODULE_ROOT" apply "$probe_dir/cmake-4.5.1-darwin-cuda.patch"
git -C "$PYTORCH_SOURCE" apply "$probe_dir/pytorch-v2.8.0-darwin-cuda.patch"
git -C "$PYTORCH_SOURCE/third_party/cutlass" apply \
  "$probe_dir/cutlass-ad7b2f5-darwin-libcxx.patch"
# Apply this only for the sm_86-only PyTorch build described above.
git -C "$PYTORCH_SOURCE" apply "$probe_dir/pytorch-v2.8.0-nvk-sm86-only.patch"
python3 "$probe_dir/stage-toolkit.py" "$BUILD_OUT/toolkit" --sdk "$CUDA_SDK" \
  --libdevice "$CUDA_LIBDEVICE" --include "$CUDA_RUNTIME_INCLUDE" \
  --include "$CUDA_CRT_INCLUDE" --include "$CCCL_INCLUDE" \
  --include "$CURAND_INCLUDE" --include "$CUBLAS_INCLUDE" \
  --include "$CUFFT_INCLUDE" --include "$CUSOLVER_INCLUDE" \
  --include "$CUSPARSE_INCLUDE" --include "$NVRTC_INCLUDE" \
  --include "$CUDNN_INCLUDE"

export NVK_CUDA_COMPILE_OBJECT="$CUDA_SDK/bin/compile-cu-object"
export NVK_CUDA_HOST_CXX="$(xcrun --find clang++)"

"$CMAKE_BIN" -S "$probe_dir" -B "$BUILD_OUT/native-pytorch-probe" -G Ninja \
  -DNVK_DARWIN_CUDA=ON -DCMAKE_CUDA_COMPILER="$CLANG" \
  -DCMAKE_OSX_SYSROOT="$MACOS_SYSROOT" \
  -DCMAKE_USER_MAKE_RULES_OVERRIDE_CUDA="$probe_dir/nvk-clang-cuda-rules.cmake" \
  -DTORCH_NVKCuda_ROOT="$CUDA_SDK" -DTORCH_NVKCuda_CMAKE_DIR="$probe_dir" \
  -DTORCH_NVKCuda_TOOLKIT_ROOT="$BUILD_OUT/toolkit" -DPYTORCH_SOURCE="$PYTORCH_SOURCE"
"$CMAKE_BIN" --build "$BUILD_OUT/native-pytorch-probe"
"$BUILD_OUT/native-pytorch-probe/pytorch_cuda_discovery_probe"
```

This path uses Clang's actual compiler identification and CMake's native
CUDA object rules. The PyTorch module imports the SDK's Mach-O libraries
and checks the CUDA 12.9 headers. The probe loaded cuDNN 9.28.1 and matched
513 vector-add outputs on the RTX 3080. The full PyTorch source also
configured and generated targets with `USE_CUDA`, `USE_CUDNN`, `USE_NVRTC`
and `BUILD_PYTHON` enabled. The native `torch_cuda` target compiled both
Hardshrink and Softshrink CUDA objects. Linking those objects into the
[ATen host harness](PYTORCH-ATEN.md) passed the forward and
backward Hardshrink tests for 1,025 contiguous and 129 strided values.
The Darwin CUDA link rules use `-Wl,-no_fixup_chains` to rebase
Clang's fatbin wrapper pointers. For the complete `torch_cuda` link,
also use Xcode's `-Wl,-ld_classic`. A native Python 3.12 extension
verified CUDA initialization, vector arithmetic, cross-stream events,
graph replay, SVD, elementwise autograd and FP32 cuDNN convolution training on
the RTX 3080. The smoke test runs concurrent cuDNN, cuSOLVER and classic cuBLAS
calls from two host threads. It checks FP32 matrix products and gradients, and
real and complex LU solves and gradients for single matrices and batches.
[Framework coverage](SDK-API-VALIDATION.md#pytorch-cuda-toolchain-on-intel-macos)

Scaled dot-product attention checks force a backend and compare FP16 or BF16
CUDA results with an independent CPU FP32 reference. The training cases also
compare query, key and value gradients. The default suite includes causal and
noncausal cuDNN inference and training through PyTorch's bundled Frontend,
including eager dropout training and CUDA Graph replay. Dropout fixtures infer
the keep mask from attention over an identity value matrix, use that mask to
compute CPU FP32 gradients, and check seed repeatability and generator offset
advancement. The default also includes causal training through PyTorch's math
backend. The math cases cover noncausal training when selected individually.
The cuDNN cases also check broadcast additive masks, per-batch and per-head
additive masks, and boolean masks in FP16 and BF16. An entirely masked query
row has zero output and query gradient. An entirely masked batch also has
zero key and value gradients. The masked dropout cases cover fully masked
rows in eager execution and CUDA Graph replay, including generator
advancement and comparison to the CPU FP32 reference.

```sh
python3 tests/pytorch-toolchain/pytorch_python_smoke.py "$TORCH_PYTHON_ROOT" \
  --case cudnn-sdpa-fp16 --case cudnn-sdpa-bf16
python3 tests/pytorch-toolchain/pytorch_python_smoke.py "$TORCH_PYTHON_ROOT" \
  --case cudnn-sdpa-fp16-dropout-causal --case cudnn-sdpa-bf16-dropout-causal-capture
python3 tests/pytorch-toolchain/pytorch_python_smoke.py "$TORCH_PYTHON_ROOT" \
  --case cudnn-sdpa-fp16-mask-broadcast --case cudnn-sdpa-bf16-mask-dropout-capture
python3 tests/pytorch-toolchain/pytorch_python_smoke.py "$TORCH_PYTHON_ROOT" \
  --case cudnn-sdpa-fp16-all-blocked-batch \
  --case cudnn-sdpa-bf16-mask-dropout-fully-masked-row-capture
```

Run the Python GPU fixture against an existing local PyTorch install by
passing the directory that contains its `torch/` package.

```sh
PYTHONPATH="$TORCH_PYTHON_ROOT" python3 \
  tests/pytorch-toolchain/pytorch_python_smoke.py "$TORCH_PYTHON_ROOT"
```

### BF16 BatchNorm training through cuDNN

Apply the optional patch to the PyTorch v2.8.0 source before building it for
this SDK. It selects cuDNN for rank-4 BF16 training with FP32 affine tensors.
FP32 and FP16 behavior follows the standard path. Other BF16 configurations
retain PyTorch's native dispatch.

```sh
git -C "$PYTORCH_SOURCE" apply "$PWD/tests/pytorch-toolchain/pytorch-v2.8.0-nvk-bf16-batchnorm.patch"
```

After building PyTorch, run the fixture from the unpacked SDK with that
build and its SDK libraries selected. It checks both contiguous and
channels-last layouts, the cuDNN dispatch boundary, forward output, input and
affine gradients, and updated running statistics against an FP64 reference.

```sh
PYTHONPATH="$TORCH_PYTHON_ROOT" python3 \
  tests/pytorch-toolchain/pytorch_batchnorm_training.py "$TORCH_PYTHON_ROOT" --dtype bf16
```

The PyTorch CUDA rules set `NVK_CUDA_HOST_ABI_COMPAT_VERSION=17` by default
to match the C++ ABI of the Apple Clang compiler used by the PyTorch CXX
objects. The wrapper passes this setting to the host frontend only.
Set the variable explicitly for a different host compiler. With a full
PyTorch checkout, configure the probe with `-DTRY_PYTORCH_HOST_ABI=ON` and
build the `pytorch_tensorbase_abi_probe` object to inspect the
`TensorBase::const_data_ptr` symbols.

PyTorch's `CUDA::nvtx3` interface target also carries the include directory
for the real NVIDIA NVTX3 headers. The CMake dependency check validates
`nvtx3/nvtx3.hpp`, including when `nvtx3_dir` already exists in the cache, so
CUDA profiler sources use the vendor implementation rather than a stub.
