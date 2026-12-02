# CUDA Driver API subset for Intel macOS and NVK

This standalone x86-64 library launches precompiled NVIDIA kernels on a GPU already managed by HighDelay's NVK driver. Native macOS programs link against `libcuda_nvk.dylib` and use the declarations in [cuda_subset.h](cuda_subset.h). The build produces the library and two examples in the local build directory.

## Build and run

Use Xcode Command Line Tools, Khronos Vulkan-Headers, and the installed HighDelay NVK ICD. The default header directory is `~/Vulkan-Headers/include`. Set `VULKAN_HEADERS` to the include directory of another Vulkan-Headers checkout when needed.

```sh
make -C cuda
make -C cuda probe
make -C cuda test
```

The default ICD is `/Library/GPUBundles/nvmtl/libvulkan_nouveau.dylib`. To test a matching standalone NVK build, set `CUDA_VK_ICD_LIBRARY` to its absolute dylib path. The library opens that ICD directly and requires an NVIDIA device, Vulkan buffer device addresses and `VK_NVX_binary_import`. Building and running the examples uses the two included cubins.

## Calling the library

Compile GPU code for the card with a CUDA Toolkit that supports its architecture. For a desktop RTX 3080, use `nvcc -arch=sm_86 --cubin kernel.cu -o kernel.cubin`. Compile the host executable with the macOS toolchain and link it to `libcuda_nvk.dylib`. The included vector example shows the full sequence.

- Initialize the driver and create one context with flags set to zero.
- Load the ELF cubin using `cuModuleLoad` and look up the kernel with `cuModuleGetFunction`.
- Allocate device buffers and upload input. Device pointers are 64-bit addresses in the same NVK device that submits the work.
- Pass a pointer to each argument value in the `kernelParams` array, then launch on the default stream. Launches wait for completion. Read the output back and release the allocations, module and context.

The implemented interface supports one calling thread, one active context and mapped Vulkan buffers. It covers direct cubins with compatible native GPU code. Source-level CUDA Runtime calls, PTX JIT, fatbins, streams and general cuBLAS, cuDNN, PyTorch or llama.cpp integration require additional work.

## Hardware verification

On Intel macOS 26.7.4 with a desktop GeForce RTX 3080 (GA102, sm_86), both programs used the installed NVK ICD. The vector kernel produced the exact unsigned sums for 1, 64, 65 and 4099 elements, with intact guard words. The scalar FP32 GEMM kernel from macuda ran unchanged for all four matrix-transpose combinations. Each of the 399 elements in every result matched the CPU reference exactly, including the contribution from the initial output matrix.

The [vector fixture](kernels/README.md) includes source and a reproducible build. The [GEMM fixture](kernels/macuda/README.md) includes the upstream revision, binary hash, kernel source excerpt and license.
