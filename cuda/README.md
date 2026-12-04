# Develop the Hackintosh-cuda inference runtime

[简体中文](README.zh-CN.md)

Hackintosh-cuda adapts the CUDA paths used by local LLM inference on Intel
x86-64 macOS. Development focuses on GPU compatibility, numerical correctness,
memory use, and inference performance. For the shipped llama.cpp runtime,
see the [installation guide](inference/README.md) and [supported configurations](INFERENCE-COMPATIBILITY.md).

Training and fine-tuning are outside the development and release scope. Earlier
framework ports, gradient tests, and general SDK probes are kept in
[experimental records](experiments/README.md).

## Requirements

- Intel x86-64 macOS and Xcode Command Line Tools.
- A working [NVIDIA macOS driver](https://github.com/GeekAudio/nvidia-macos-driver)
  and an NVK renderer exposing an NVIDIA compute queue, buffer device addresses,
  and `VK_NVX_binary_import`. Use the compatibility list to identify the tested board and OS.
- Khronos Vulkan-Headers. Set `VULKAN_HEADERS` to the checkout's `include`
  directory. The default is `~/Vulkan-Headers/include`.

The SDK loads its bundled `renderer/libvulkan_nouveau.dylib` when present.
Otherwise, it uses `/Library/GPUBundles/nvmtl/libvulkan_nouveau.dylib`. Set
`CUDA_VK_ICD_LIBRARY` to select a renderer for one process. The
[renderer patch](renderer/nvk-module-globals.patch) provides device globals
and the SM86 generic shared and local address windows used by the tested
inference backend.

## Build and run

From the repository root, build the vector probe and check Driver loading and
execution on the released RTX 3080 configuration:

```sh
make -C cuda build/vector_add
cuda/build/vector_add --probe
cuda/build/vector_add cuda/kernels/vector_add.sm_86.cubin
cuda/build/vector_add --memory cuda/kernels/vector_add.sm_86.cubin
```

The build directory defaults to `cuda/build`. The checked-in cubin keeps this
test independent of the NVIDIA compiler. For another architecture, follow the
[GPU porting guide](GPU-PORTING.md) and use a matching device image.

When changing inference behavior, verify [device globals](tests/device_globals/README.md)
and the [llama.cpp CUDA backend](tests/ggml-graph/README.md) as applicable.
The [inference API checks](COMPATIBILITY.md) describe the GPU evidence to retain.

## Compile CUDA C at runtime

In a development SDK, `bin/cache-nvrtc` prepares the NVIDIA NVRTC 12.9.86 worker
inputs. For an offline install, use `bin/cache-nvrtc --wheel /path/to/wheel.whl`.
The helper verifies the wheel and extracted files. The vendor compiler is
loaded from the user cache. `NVK_CUDA_LIBNVRTC` and
`NVK_CUDA_NVRTC_BUILTINS` can select an alternate cache using absolute paths.

Call `nvrtcGetSupportedArchs` to check the compiler's architecture list. Pass
`--gpu-architecture=sm_86` to `nvrtcCompileProgram`, then use
`nvrtcGetCUBINSize` and `nvrtcGetCUBIN` to retrieve the native image.
For PTX, pass the virtual target `compute_86` and use `nvrtcGetPTXSize` and
`nvrtcGetPTX`. The Driver uses a separately cached nvJitLink for PTX loading
on the tested configuration. Compiler output and GPU execution are
verified separately.

## Build an inference release

Use [the inference packager](inference/package.sh) with the hardware-validated
development SDK and llama.cpp build. Its inputs are the SDK directory, the
staged llama.cpp directory, the release version, and the output directory.
Pass an optional fifth argument for a staged Blackwell `sm_120` profile. Its `bin/`
contains the `KERNEL_SM=120` Driver, Runtime, cuBLAS and cuBLASLt libraries,
`vector_add` and the strict-linked `sm_120` `libggml-cuda.dylib`. Put the
matching native images under `cuda/kernels/`. Record `target=sm_120`,
the matching SDK `source_commit`, `llama_tools_commit=08dc1cea` and
`cuda_graphs=enabled` in `VERSION`, and cover the staged files with
`SHA256SUMS`. The launcher uses installed NVK for the supported Blackwell
PCI IDs and bundled NVK for RTX 3080.
See the [llama.cpp build and verification guide](tests/ggml-graph/README.md) for
how to obtain and validate those inputs. Validate the extracted inference
archive and run a full model before publishing it.

`package-sdk.sh` assembles the developer SDK used as a build and regression
input. Its experimental recipes are indexed in the
[developer regression record](experiments/SDK-REGRESSION.txt).
