# NVK-backed CUDA Compatibility SDK for Intel macOS

This experimental SDK lets native x86-64 macOS programs call a limited CUDA-compatible C API and run compatible NVIDIA `sm_86` cubins on the installed NVK driver. It builds host libraries with Apple Clang. It is not the NVIDIA CUDA Toolkit, and an API symbol in the headers does not imply support for the full CUDA API.

See [COMPATIBILITY.md](COMPATIBILITY.md) for the implemented API ranges, hardware evidence, and current validation limits.

## Requirements

- Intel x86-64 macOS with Xcode Command Line Tools.
- The HighDelay/GeekAudio NVK driver and a compatible NVIDIA GPU. RTX 3080 / GA102 `sm_86` is the tested configuration.
- Khronos Vulkan-Headers, available at `~/Vulkan-Headers/include` by default. Set `VULKAN_HEADERS` to another checkout when needed.
- For the included binary fixtures, no CUDA Toolkit is needed. Device images are prebuilt and target `sm_86`.

The backend opens `/Library/GPUBundles/nvmtl/libvulkan_nouveau.dylib` by default. To test another installed NVK build, set `CUDA_VK_ICD_LIBRARY` to its absolute dylib path. The Vulkan implementation must expose an NVIDIA device, buffer device addresses, and `VK_NVX_binary_import`.

## Build and run

```sh
make -C cuda
make -C cuda probe
make -C cuda test
```

The build directory defaults to `cuda/build`; override it with `OUT=...`. `probe` reports the detected device. `test` runs the vector, GEMM, Runtime, cuBLAS, cuDNN, memory-loaded cubin/fatbin, and Clang host-launch checks and therefore requires the NVK driver and GPU. The cuBLAS and cuDNN libraries find their bundled cubin fixtures relative to the SDK by default. Override those paths with `NVK_CUDA_GEMM_CUBIN` or `NVK_CUDNN_CUBIN` when storing images elsewhere.

## API coverage

| Library | Supported subset |
| --- | --- |
| `libcuda_nvk.dylib` | Device query, one context, memory allocation and synchronous copies, module/function lookup, and kernel launch on the default stream or an explicit stream. See [`cuda_subset.h`](cuda_subset.h). |
| `libcudart_nvk.dylib` | Basic device, allocation, copy, memset, synchronization, and error APIs; Clang-generated launch stubs for registered prebuilt cubins. |
| `libcublas_nvk.dylib` | `cublasSgemm_v2` and `cublasGemmEx` with FP32 accumulation. `GemmEx` supports FP32, FP16, and BF16 inputs with limited output/algorithm combinations. |
| `libcudnn_nvk.dylib` | cuDNN 9 legacy C API subset for FP32 contiguous NCHW/OIHW convolution. Forward supports groups, both convolution modes, stride, symmetric padding, dilation, alpha/beta, and implicit-GEMM with zero workspace. Backward-data and backward-filter use `ALGO_1`. Both backward routines passed the documented `sm_86` CPU-reference cases with official cuDNN 9.28.1 headers. |

One owner thread manages one context. Kernels on explicit streams are submitted asynchronously to one ordered Vulkan compute queue. Stream and event queries report completion from GPU fences. The default-stream launch path and host memory copies are synchronous. cuBLAS and cuDNN handles can select a stream. The shared queue serializes device execution and event timing is unavailable. The headers under `include/` describe these subsets. They are not full NVIDIA SDK headers; unsupported API calls, data types, layouts, algorithms, and stream modes are outside the implementation. The available convolution routines can participate in a narrow training loop, but do not provide the complete cuDNN training ecosystem. This SDK does not provide general cuBLAS/cuDNN, cuFFT, cuSPARSE, cuSOLVER, NVRTC, or PyTorch CUDA integration.

## Link a native host program

Use `cuda_subset.h` for Driver API declarations, or the matching headers under `include/` for Runtime, cuBLAS, and cuDNN. Link only the libraries the application uses. The package builds versioned `*_nvk.dylib` files plus conventional compatibility symlinks such as `libcuda.dylib`.

```sh
SDK=/path/to/app/SDK
mkdir -p app/bin
clang -I"$SDK/include" app.c \
  -L"$SDK/bin" -lcudart -lcublas -lcudnn -lcuda \
  -Wl,-rpath,@executable_path/../../SDK/bin -o app/bin/app
```

This runpath example assumes the extracted SDK is at `app/SDK` beside the application's `bin/` directory. The app and SDK can move together as one folder: libraries resolve sibling dependencies and default kernel fixtures relative to the SDK's `bin/` location. Set an explicit kernel environment override only when the cubin is outside that package layout.

## Build and use GPU images

The normal path is to load a compatible prebuilt `sm_86` cubin with `cuModuleLoad`. For ordinary CUDA source, a CUDA Toolkit on Linux can build device code with `nvcc -arch=sm_86 --cubin ...`; build the macOS host program separately with Clang. Checked-in fixtures and build provenance are documented in [`kernels/README.md`](kernels/README.md), [`kernels/macuda/README.md`](kernels/macuda/README.md), and [`kernels/cudnn/README.md`](kernels/cudnn/README.md).

Optional Clang routes are documented for development:

- The [`kernels/compile-cu-sm86-ptx.sh`](kernels/compile-cu-sm86-ptx.sh) script uses a Clang/LLVM build with NVPTX support to compile selected `.cu` device sources to PTX. It uses Clang's CUDA builtins; it does not supply CUDA headers, `libdevice`, host compilation, `ptxas`, or general CUDA Toolkit behavior. A separate `nvJitLink` 12.9 step can turn that PTX into an `sm_86` cubin. Kernel-specific regeneration instructions are in [`kernels/cudnn/README.md`](kernels/cudnn/README.md).
- `kernels/README.md` shows how to compile a Clang CUDA host-only `<<< >>>` stub against an embedded prebuilt NVIDIA cubin fatbin. This compiles the host launch wrapper; it does not compile the device kernel.
- [`kernels/build-cu-app.sh`](kernels/build-cu-app.sh) builds one `.cu` source into an executable by compiling its device code with Clang/LLVM, linking the cubin with nvJitLink, packaging it with NVIDIA nvFatbin, and compiling the host launch stub. It requires explicitly supplied `libnvJitLink.so.12` and `libnvfatbin.so.12`; neither those libraries nor the LLVM toolchain are bundled.

Optional PTX loading uses the `ptxjit` helper beside `libcuda_nvk.dylib`: `cuModuleLoad` accepts PTX file paths, and `cuModuleLoadDataEx` accepts in-memory PTX with zero JIT options. Set `NVK_CUDA_NVJITLINK` to a compatible x86-64 Linux `libnvJitLink.so.12`. The helper runs offline, uses NVIDIA nvJitLink 12.9 entry points, targets `sm_86`, and enforces limits of 16 MiB PTX, 256 MiB output cubin, and 60 seconds per compilation. PTX JIT from memory and uncompressed cubin fatbins both pass the GPU memory-loading checks; `make -C cuda test-ptx` exercises file and memory PTX loading when `NVK_CUDA_NVJITLINK` is set. The loader does not provide NVRTC. Compressed and PTX-only fatbins remain unsupported.

To rebuild the optional PTX fixture and run both loading paths:

```sh
cuda/kernels/compile-cu-sm86-ptx.sh \
  cuda/kernels/vector_add.cu cuda/kernels/vector_add.clang.ptx
NVK_CUDA_NVJITLINK=/path/to/libnvJitLink.so.12 make -C cuda test-ptx
```

## Hardware validation

On Intel x86-64 macOS 26.7.4 with an RTX 3080 (`sm_86`), the recorded Driver API and Runtime vector-add checks passed at 1, 64, 65, and 4099 elements. The Driver API also passed those lengths with a memory-loaded ELF cubin, uncompressed cubin fatbin, and Clang-generated PTX. The imported GEMM matched its CPU reference exactly for all four transpose pairs. Runtime plus cuBLAS SGEMM passed nine N/T/C pairs and bounds/error checks; `cublasGemmEx` passed FP32, FP16, and BF16 input/output combinations with guarded outputs. cuDNN 9 forward passed three CPU-reference comparisons and its negative/error checks, and compiled against official cuDNN 9.28.1 headers. Backward-data and backward-filter `ALGO_1` each passed two shapes against a CPU reference with max absolute error 0, also with official headers. The cases include batch/grouping, filter flip, beta-zero with NaN initial output, stride, padding, and dilation. A 1x1 FP32 convolution learned y = 3x on four samples. Training loss reached exact zero after 25 GPU weight updates in each of three runs. The host calculated the loss and output gradients. The Clang-generated host launch stub passed at 65 elements.

## Package a relocatable SDK

Build first, then package the matching libraries, headers, examples, tests, and kernel fixtures:

```sh
make -C cuda
cuda/package-sdk.sh --output-dir ./dist
```

The archive includes `bin/clang_host_vector_add`, `bin/make_nvfatbin`, their source/header files, the official NVIDIA nvFatbin fixture, the Clang-generated `vector_add.clang.ptx`, and the cuDNN forward/backward cubins and tests. It also includes the optional `kernels/build-cu-app.sh` workflow. The SDK does not bundle LLVM or NVIDIA shared libraries.

The package script checks the fixed fixture hashes and PTX targets/entries, then validates staged Mach-O architectures, signatures, dylib dependencies, archive paths, and the SHA-256 manifest. It does not build the SDK or run GPU tests. Its dirty check covers SDK input paths; use `--allow-dirty` for a clearly labeled local snapshot when those inputs are modified. The extracted SDK uses relative library and kernel paths and still requires the installed NVK driver and a supported NVIDIA GPU.
