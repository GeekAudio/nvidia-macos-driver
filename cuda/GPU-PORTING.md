# Porting Hackintosh-cuda to more NVIDIA GPUs

[简体中文](#简体中文)

This guide covers qualifying NVIDIA boards for local inference on Intel x86-64 macOS. Hackintosh-cuda uses the macOS kernel driver and NVK Vulkan renderer to execute CUDA kernels. See the [inference compatibility list](INFERENCE-COMPATIBILITY.md) for validated boards and workloads and the [evidence collection guide](GPU-EVIDENCE.md) for new board reports.

## Choose the porting scope

Look up the board's compute capability in NVIDIA's [current](https://developer.nvidia.com/cuda/gpus) or [legacy GPU table](https://developer.nvidia.com/cuda/gpus/legacy). Verify the actual PCI vendor, device and subsystem IDs on the test machine. Record the full compiler target, including any architecture suffix. `sm_*` selects native GPU code for a cubin. `compute_*` selects a virtual architecture for PTX. Confirm the two targets independently in `nvcc --list-gpu-code` and `nvcc --list-gpu-arch`. [NVCC target options](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/)

| Starting point | Work needed |
| --- | --- |
| New board with an existing SDK target | Qualify the board in the driver and renderer, verify its PCI mapping and test the existing device images and libraries before rebuilding them. |
| Different target within the same compute-capability major version | Start with a native cubin for the new target. If considering reuse of an older cubin, check NVIDIA's compatibility rules, then verify that exact image and the library that uses it on NVK. |
| Different compute-capability major version | Build native images for the new target or JIT compatible PTX. Qualify the compiler, renderer import, launch ABI and library kernels together. |
| Board fails to initialize or lacks compute support in NVK | Begin with the kernel driver or renderer before extending the SDK's device table. |

NVIDIA documents `sm_86` cubin compatibility on Ada under its CUDA stack. Architecture-specific and family-specific targets have additional restrictions. Treat these rules as inputs to the port and verify actual NVK import and execution for every reused image. [CUDA binary and PTX compatibility](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/cuda-platform.html#binary-compatibility)

## Build a test image

From the repository root on a machine with NVIDIA `nvcc`, such as a Linux build host, set `TARGET` to the native target. Compilation does not require the target GPU. Copy the resulting cubin to the Intel Mac for execution tests.

```sh
: "${TARGET:?Set TARGET to the native CUDA target from nvcc --list-gpu-code}"
CUBIN="vector_add.${TARGET}.cubin"
nvcc --version
nvcc -arch="$TARGET" --cubin cuda/kernels/vector_add.cu -o "$CUBIN"
cuobjdump --dump-elf "$CUBIN"
```

Check the ELF target and the `vector_add` entry and record the cubin's SHA-256. To test PTX as a separate input, set `VIRTUAL_TARGET` to the selected `compute_*` target.

```sh
: "${VIRTUAL_TARGET:?Set VIRTUAL_TARGET from nvcc --list-gpu-arch}"
nvcc -arch="$VIRTUAL_TARGET" --ptx cuda/kernels/vector_add.cu \
    -o "vector_add.${VIRTUAL_TARGET}.ptx"
```

On Intel macOS, the [SDK NVRTC workflow](README.md#compile-cuda-c-at-runtime) can generate a cubin for an architecture supported by the cached compiler. Check `nvrtcGetSupportedArchs` for the numeric compute capability and compile with `--gpu-architecture=<native-target>`. Use `nvrtcGetCUBINSize` and `nvrtcGetCUBIN` to save the image. For PTX, compile with the virtual target and use `nvrtcGetPTXSize` and `nvrtcGetPTX`. NVIDIA's [macOS developer tools](https://developer.nvidia.com/nvidia-cuda-toolkit-13_4_0-developer-tools-mac-hosts) provide host-side profiling for supported target platforms. The driver and SDK in this guide provide local execution. [NVRTC API](https://docs.nvidia.com/cuda/archive/12.9.1/nvrtc/index.html)

## Port and test in order

1. **Driver and renderer.** Verify that the [macOS driver](https://github.com/GeekAudio/nvidia-macos-driver) initializes the board and that NVK enumerates the intended NVIDIA device with a compute queue, buffer device addresses and `VK_NVX_binary_import`. Record the macOS build, kernel driver revision and renderer revision. Check the [NVK patch](renderer/nvk-module-globals.patch) for module globals and architecture-dependent shared and local address setup. [Vulkan cubin import extension](https://docs.vulkan.org/refpages/latest/refpages/source/VK_NVX_binary_import.html)
2. **Device identification.** Extend [`device_info.c`](device_info.c) with confirmed device IDs and compute capabilities. Check that both the Driver and Runtime report the actual capability, memory and launch limits. Use the same per-device target for module loading, JIT, linking and library selection. On a multi-GPU host, confirm that every test ran on the intended NVIDIA device.
3. **Image loading and execution.** Check native ELF validation in [`cubin_elf.h`](cubin_elf.h), mixed image selection in [`fatbin_image.c`](fatbin_image.c), and target selection in [`ptx_loader.c`](ptx_loader.c), [`driver_link.c`](driver_link.c) and [`kernels/ptxjit.c`](kernels/ptxjit.c). Check Runtime fatbin registration and the [CUDA host-object compiler](kernels/compile-cu-object.sh) as well. Several paths currently assume `sm_86`. Test native cubins from disk and memory, compatible PTX, mixed fatbins and rejection of unsupported images. Check kernel arguments, device symbols and memory address spaces.
4. **Inference libraries and workload.** Qualify the device images used by the inference backend. Verify memory copies, stream and event ordering, CUDA Graph capture and replay, and compare inference operators against references. Run [llama.cpp](tests/ggml-graph/README.md) with a full model. Record the GPU, layer offload, output and any throughput measurements.
5. **Package and regression.** Update kernel lookup, [build fixtures](Makefile), and [inference packaging](README.md#build-an-inference-release) together. Verify the extracted package, its `VERSION` and `SHA256SUMS`, and the libraries and renderer it actually loads. Repeat the smoke tests on the target board and run regressions on previously verified hardware. Publish the tested board, macOS and driver combination with the measured coverage.

### First hardware test

After preparing the driver and SDK, follow the [build prerequisites](README.md#build-and-run). From the repository root on Intel macOS, set `TARGET` to the same value used to build the cubin. Set `CUDA_VK_ICD_LIBRARY` to the absolute NVK dylib path if using a separate renderer build.

```sh
: "${TARGET:?Set TARGET to the target used for the test cubin}"
CUBIN="vector_add.${TARGET}.cubin"
make -C cuda probe
cuda/build/vector_add "$CUBIN"
cuda/build/vector_add --memory "$CUBIN"
```

| Check | Expected result or next place to inspect |
| --- | --- |
| `make -C cuda probe` | The intended NVIDIA GPU appears with the expected `Compute capability` line. If initialization fails, inspect the driver, active renderer and compute features. If only the capability line is missing or wrong, inspect the PCI mapping. |
| Both `vector_add` runs | Each prints `PASS vector_add` for 1, 64, 65 and 4099 elements with output values and guards checked. Errors before Vulkan import point to image selection or ELF validation. `vkCreateCuModuleNVX` errors point to the renderer import stage. Launch, synchronization or value failures warrant checking the kernel ABI and execution. |
| Expanded suite | Run [device-global tests](tests/device_globals/README.md), `make -C cuda test-generic-address-spaces` after porting their fixtures. Then run the full model with the CUDA backend. A test using a prebuilt image may still be exercising the original target. |

In a community report, include the board and PCI IDs, macOS build, kernel driver and NVK revisions, SDK commit, compiler version, exact commands and target flags, image SHA-256, and the first failure or the measured results. Report compilation, module import, numerical execution, library coverage and application coverage as separate results. A GPU shown in System Information establishes board identification.

## Example: RTX 4060 Ti (`sm_89`)

The RTX 4060 Ti is an Ada GPU with compute capability 8.9. Run the build commands with `TARGET=sm_89` and `VIRTUAL_TARGET=compute_89`. CUDA Toolkit 11.8 introduced native Ada code generation. The SDK's NVRTC 12.9 path can also produce the `sm_89` cubin on Intel macOS. These steps produce files for testing. The RTX 4060 Ti requires the hardware acceptance above before it can be listed as supported. [NVIDIA GPU table](https://developer.nvidia.com/cuda/gpus) · [Ada compiler support](https://docs.nvidia.com/cuda/ada-compatibility-guide/)

For numerical testing, build the diagnostic targets from the RTX 5080
example below with `KERNEL_SM=89` in a separate output directory. Use
cuBLAS and cuBLASLt cubins from the same source revision. The classic cuBLAS GEMM
uses `kernels/macuda/tinyblas_gemm_f32.cu`. Compile its PTX with NVRTC
`--gpu-architecture=compute_89`, then use `ptxjit --arch=sm_89` to generate
`kernels/macuda/gemm.sm_89.cubin`. Select the bundled renderer from the
[Issue #1 diagnostic](GPU-EVIDENCE.md#recheck-issue-1-with-the-bundled-renderer)
for the numerical test. The system 3.0.5 renderer can serve as a control.

## Example: RTX 5080 (`sm_120`)

The RTX 5080 with PCI ID `10de:2c02` maps to CUDA capability 12.0. Build the
Driver, Runtime, cuBLAS and cuBLASLt diagnostic targets in a dedicated output
directory. `KERNEL_SM=120` selects the packaged cuBLAS kernel filenames and
the Runtime target used when compiler registration happens before Driver
initialization. After initialization the Driver selects fatbin and PTX JIT
targets using the device's PCI ID.

```sh
out="$PWD/cuda/build/sm120"
make -C cuda KERNEL_SM=120 OUT="$out" \
  "$out/vector_add" "$out/runtime_vector_add" "$out/gemm_ex" \
  "$out/cublaslt_matmul" "$out/ptxjit" "$out/make_nvfatbin"
"$out/ptxjit" --arch=sm_120 "$NVJITLINK" cuda/kernels/vector_add.ptx "$out/vector_add.sm_120.cubin"
export CUDA_VK_ICD_LIBRARY=/Library/GPUBundles/nvmtl/libvulkan_nouveau.dylib
"$out/vector_add" --probe
"$out/vector_add" "$out/vector_add.sm_120.cubin"
"$out/vector_add" --memory "$out/vector_add.sm_120.cubin"
"$out/runtime_vector_add" "$out/vector_add.sm_120.cubin"
```

Set `NVJITLINK` to the official x86-64 nvJitLink 12.9 library before running
the commands. The matrix tests require matching cuBLAS and cuBLASLt cubins.
Use the NVK renderer installed by the RTX 5080's driver. A model test also
requires a llama.cpp backend built with `sm_120` device images. The released
backend carries RTX 3080 device images.

## 简体中文

本指南用于在 Intel x86-64 macOS 上验证 NVIDIA 板卡的本地推理适配。Hackintosh-cuda 通过 macOS 内核驱动和 NVK Vulkan 渲染器执行 CUDA kernel。已验证的板卡和工作负载见[推理兼容列表](INFERENCE-COMPATIBILITY.md)，新显卡测试和提交方法见[适配资料提取](GPU-EVIDENCE.md)。

### 选择移植路线

从 NVIDIA 的[现有显卡表](https://developer.nvidia.com/cuda/gpus)或[旧款显卡表](https://developer.nvidia.com/cuda/gpus/legacy)查询计算能力，再核对真机的 PCI 厂商、设备及子系统 ID。用 `nvcc --list-gpu-code` 确认原生目标 `sm_*`，用 `nvcc --list-gpu-arch` 确认 PTX 虚拟目标 `compute_*`。若架构带后缀，记录完整目标名称。[NVCC 目标选项](https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/)

| 起点 | 需要完成的工作 |
| --- | --- |
| 同一 CUDA 目标的新板卡 | 验证驱动、NVK 和 PCI 映射，先测试现有设备镜像和库内核。 |
| 计算能力主版本相同的新目标 | 先生成新目标的原生 cubin。复用旧 cubin 时按 NVIDIA 规则核对，再验证这份镜像和调用它的库能在 NVK 上执行。 |
| 计算能力主版本不同的新目标 | 重编原生镜像或对兼容 PTX 做 JIT，验证工具链、渲染器导入、启动 ABI 和库内核。 |
| 板卡初始化或 NVK 计算前置条件失败 | 先处理内核驱动或渲染器，再扩展 SDK 设备表。 |

架构及家族专用目标有额外限制。NVIDIA 官方 CUDA 栈关于 `sm_86` 在 Ada 上的兼容规则可以用于判断候选镜像，NVK 的导入和执行需要逐个验证。[CUDA 二进制与 PTX 兼容性](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/cuda-platform.html#binary-compatibility)

### 构建测试镜像

在装有 `nvcc` 的构建机上执行[上面的构建命令](#build-a-test-image)。设置 `TARGET` 生成 cubin，设置 `VIRTUAL_TARGET` 生成 PTX。编译无需目标显卡。检查 ELF 里的目标架构、`vector_add` 入口和文件 SHA-256，再把镜像复制到待测 Intel Mac。

在 Intel macOS 上也可按 [SDK NVRTC 说明](README.zh-CN.md#运行时编译-cuda-c)编译。用 `nvrtcGetSupportedArchs` 查询编译器支持的计算能力，指定 `--gpu-architecture=<原生目标>` 后用 `nvrtcGetCUBINSize` 和 `nvrtcGetCUBIN` 取出 cubin。生成 PTX 时指定虚拟目标，再用 `nvrtcGetPTXSize` 和 `nvrtcGetPTX` 取出结果。NVIDIA 的 macOS 开发工具提供面向受支持目标系统的远程分析，本地执行由本指南所述的驱动和 SDK 提供。[NVIDIA macOS 开发工具](https://developer.nvidia.com/nvidia-cuda-toolkit-13_4_0-developer-tools-mac-hosts) · [NVRTC 接口](https://docs.nvidia.com/cuda/archive/12.9.1/nvrtc/index.html)

### 按顺序移植和验收

1. **驱动和渲染器。** 记录 macOS 构建号、[内核驱动](https://github.com/GeekAudio/nvidia-macos-driver)和 NVK 版本。确认 NVK 枚举到目标 NVIDIA 设备，并提供计算队列、buffer device address 和 `VK_NVX_binary_import`。查阅 [NVK 补丁](renderer/nvk-module-globals.patch)中的模块全局变量和共享、局部地址空间设置。
2. **设备识别。** 在 [`device_info.c`](device_info.c) 中加入已核验的设备 ID 和计算能力，检查 Driver 和 Runtime 报告的能力、显存及启动限制。让模块加载、JIT、链接和库选择基于同一个设备目标。多显卡机器要核对每项测试实际使用的 GPU。
3. **镜像加载与运行。** 检查 [cubin ELF](cubin_elf.h)、[fatbin](fatbin_image.c)、[PTX 加载](ptx_loader.c)、[Driver 链接](driver_link.c)、[nvJitLink 工具](kernels/ptxjit.c)、Runtime 注册和 [CUDA 对象编译器](kernels/compile-cu-object.sh)中的架构假设。验证 cubin 的文件和内存加载、PTX JIT、混合 fatbin 选择及不兼容镜像报错，检查内核参数和设备地址空间。
4. **推理库和应用。** 验证推理后端实际使用的内核、拷贝、流和事件顺序及 CUDA Graph，并将算子结果与参考值对比。用 [llama.cpp](tests/ggml-graph/README.md) 跑完整模型，记录 CUDA 设备、GPU 卸载层数和输出，以及实际测得的吞吐。
5. **安装包和回归。** 同步更新镜像查找、[构建测试](Makefile)和[推理打包流程](README.md#build-an-inference-release)。核对解包后的 `VERSION`、`SHA256SUMS` 和实际载入的库、渲染器。在新板卡上复测，并在已有支持板卡上做回归。公布实际通过测试的板卡、macOS、驱动组合和覆盖范围。

#### 首次真机测试

准备驱动和 SDK 后，按[构建与运行](README.zh-CN.md#构建与运行)配置环境。在 Intel macOS
的仓库根目录指定与编译 cubin 相同的 `TARGET`。若使用独立构建的 NVK 渲染器，
将 `CUDA_VK_ICD_LIBRARY` 设为该渲染器动态库的绝对路径。

```sh
: "${TARGET:?Set TARGET to the target used for the test cubin}"
CUBIN="vector_add.${TARGET}.cubin"
make -C cuda probe
cuda/build/vector_add "$CUBIN"
cuda/build/vector_add --memory "$CUBIN"
```

| 检查 | 预期结果或排查方向 |
| --- | --- |
| `make -C cuda probe` | 应报告目标 NVIDIA 显卡及预期的 `Compute capability`。初始化失败时检查驱动、当前渲染器和计算特性。仅缺计算能力或数值有误时查 PCI 映射。 |
| 两种 `vector_add` 加载方式 | 各自应通过 1、64、65、4099 个元素的结果与边界检查。Vulkan 导入前失败时检查 ELF 和镜像选择；`vkCreateCuModuleNVX` 失败时检查 NVK 导入。启动、同步或输出值失败时检查内核 ABI 和执行。 |
| 扩展测试 | 适配测试镜像后，运行[设备全局变量测试](tests/device_globals/README.zh-CN.md)及 `make -C cuda test-generic-address-spaces`，再用 CUDA 后端做整模型推理。使用预编译镜像的测试可能仍在使用原目标。 |

社区报告应附板卡及 PCI ID、macOS 构建号、驱动和 NVK 版本、SDK 提交、编译器版本、复现命令、目标参数、镜像 SHA-256，以及第一个错误或实际数值。分别记录编译、导入、真机运算、库和应用结果。系统信息可用于核对板卡身份。

### 示例：RTX 4060 Ti 怎么获取 `sm_89`

RTX 4060 Ti 属于 Ada，计算能力是 8.9。在构建命令中设置 `TARGET=sm_89` 可生成 `vector_add.sm_89.cubin`，设置 `VIRTUAL_TARGET=compute_89` 可生成 PTX。CUDA Toolkit 11.8 开始提供 Ada 原生代码生成，Intel macOS SDK 的 NVRTC 12.9 路径也能生成这一 cubin。是否可提供 RTX 4060 Ti 安装包，取决于上面的板卡真机验收结果。[NVIDIA 显卡计算能力表](https://developer.nvidia.com/cuda/gpus) · [Ada 工具链支持](https://docs.nvidia.com/cuda/ada-compatibility-guide/)

数值测试在独立目录用 `KERNEL_SM=89` 构建，测试程序及 cuBLAS、cuBLASLt cubin
使用同一源码版本。经典 cuBLAS GEMM 需要先将
`kernels/macuda/tinyblas_gemm_f32.cu` 用 NVRTC
`--gpu-architecture=compute_89` 编译为 PTX，再通过 `ptxjit --arch=sm_89` 生成
`kernels/macuda/gemm.sm_89.cubin`。数值测试使用
[Issue #1 诊断包的 NVK 渲染器](GPU-EVIDENCE.md#使用包内渲染器复测-issue-1)，
系统 3.0.5 渲染器可用于对照。

### 示例：RTX 5080（`sm_120`）

PCI ID 为 `10de:2c02` 的 RTX 5080 对应 CUDA 计算能力 12.0。按上面的
[RTX 5080 命令](#example-rtx-5080-sm_120)在独立目录构建测试程序，将
`NVJITLINK` 指向官方 x86-64 nvJitLink 12.9 库。`KERNEL_SM=120` 指定 cuBLAS
内核文件名，以及 Driver 初始化前 Runtime 注册使用的目标。初始化后，Driver 根据 PCI ID
选择 fatbin 和 PTX JIT 目标。

测试使用 RTX 5080 当前安装的 NVK 渲染器。先确认探针显示 12.0，再验证文件、内存和
Runtime 注册加载。矩阵测试需要同架构的 cuBLAS 和 cuBLASLt cubin。整模型推理还需要
包含 `sm_120` 设备镜像的 llama.cpp 后端，现有发布包的后端包含 RTX 3080 镜像。
