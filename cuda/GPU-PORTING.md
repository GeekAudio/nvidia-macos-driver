# Porting Hackintosh-cuda to more NVIDIA GPUs

[简体中文](#简体中文)

The Intel macOS SDK runs CUDA kernels through the NVK Vulkan renderer and its macOS kernel driver. The [compatibility matrix](COMPATIBILITY.md) records hardware execution on the RTX 3080 (`sm_86`). This workflow applies to additional NVIDIA boards and architectures on the same host platform.

## Choose the porting scope

Look up the board's CUDA compute capability in the [NVIDIA GPU table](https://developer.nvidia.com/cuda/gpus). Select a toolkit that lists the native target in `nvcc --list-gpu-code`. Record the full target string, including any architecture suffix used by the kernel. `sm_*` selects a native GPU code target, and `compute_*` selects a virtual architecture for PTX generation. See the [NVCC target options](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-compiler-driver-nvcc/index.html#gpu-architecture-arch).

| Starting point | Work to qualify the GPU |
| --- | --- |
| New board with an existing CUDA target | Verify board and driver support, add the confirmed PCI mapping and test the existing device images on the board. |
| New CUDA target | Verify board and driver support, extend SDK target selection and loading, and build or qualify matching device images and libraries. |
| Board fails NVK initialization or binary import | Resolve the driver or renderer prerequisite before qualifying the CUDA SDK. |

## Porting steps

1. **Qualify the board and driver.** Record the GPU model, NVIDIA PCI device and subsystem IDs, macOS build, kernel driver revision and NVK renderer revision. With the [NVK driver](https://github.com/GeekAudio/nvidia-macos-driver), verify that Vulkan sees the intended NVIDIA device, exposes a compute queue, supports buffer device addresses and exposes `VK_NVX_binary_import`. Confirm that it can create and launch an imported cubin. Extend the kernel driver or renderer for the chipset if a prerequisite fails. Review the [renderer patch](renderer/nvk-module-globals.patch) for module globals and the architecture-specific CUDA shared/local address setup.
2. **Identify the device and resolve its CUDA target.** Extend the PCI-to-compute-capability mapping in [`device_info.c`](device_info.c) using confirmed board IDs, and keep unsupported IDs unclaimed. Use the selected Vulkan device to check CUDA Driver and Runtime attributes for capability, memory and launch limits. Use a common target for the device query, module loading, JIT and library kernel selection. A second board with the same compute capability may reuse the kernels after board-level tests pass.
3. **Make module loading and compilation target-aware.** Update [`cubin_elf.h`](cubin_elf.h), [`fatbin_image.c`](fatbin_image.c), [`ptx_loader.c`](ptx_loader.c), [`driver_link.c`](driver_link.c) and [`kernels/ptxjit.c`](kernels/ptxjit.c). Validate the physical SM encoded in each supported ELF ABI, select the cubin or usable PTX from mixed fatbins, and pass the selected SM to nvJitLink. Test both file and memory loads and report a clear error for incompatible images. NVIDIA documents `sm_86` cubin compatibility on Ada for its CUDA stack. The SDK currently selects `sm_86` images, so qualifying a new target still requires an NVK import and execution test. See the [NVIDIA Ada compatibility guide](https://docs.nvidia.com/cuda/ada-compatibility-guide/index.html#application-compatibility-on-the-nvidia-ada-gpu-architecture).
4. **Build matching kernels and packaging.** Start with `vector_add`, then rebuild or explicitly qualify each shipped kernel for cuBLAS, cuBLASLt, cuFFT, cuDNN, cuRAND, cuSOLVER and cuSPARSE. Check the argument ABI, device symbols, synchronization and numerical results on the target card. Update the image lookup paths, [Makefile](Makefile), [packaging script](package-sdk.sh), target identifiers and digests together. Package the verified renderer, kernels and host libraries as a matched set. Renaming an existing cubin or archive leaves its target unchanged.

## Build a test kernel

From the repository root on Linux with a CUDA Toolkit that supports your target, set `TARGET` to the selected native architecture and build the portable vector fixture. Compilation can run without a GPU.

```sh
: "${TARGET:?Set TARGET to the native CUDA architecture}"
CUBIN="vector_add.${TARGET}.cubin"
nvcc -arch="$TARGET" --cubin cuda/kernels/vector_add.cu -o "$CUBIN"
cuobjdump --dump-elf "$CUBIN"
```

Check the ELF dump for the physical SM and the `vector_add` entry. Record the compiler version, target and image checksum. For PTX, use `nvcc --ptx` with the matching `compute_*` target. On Intel macOS, the SDK's [NVRTC workflow](README.md#compile-cuda-c-at-runtime) can compile targets supported by the cached NVIDIA compiler and retrieve the cubin through `nvrtcGetCUBIN`.

## Hardware acceptance

Once the driver and SDK changes are in place, follow the [SDK build instructions](README.md#build-and-run). On the target Intel Mac, place the generated cubin in the repository root, set `TARGET` to the same value used to build it, and run the following with the matching NVK renderer selected. Set `CUDA_VK_ICD_LIBRARY` to its absolute dylib path when using a separate renderer build.

```sh
: "${TARGET:?Set TARGET to the native CUDA architecture}"
CUBIN="vector_add.${TARGET}.cubin"
make -C cuda probe
cuda/build/vector_add "$CUBIN"
cuda/build/vector_add --memory "$CUBIN"
```

Confirm the GPU name and expected compute capability in the probe output, then check for `PASS vector_add` with verified results and guard words from both loads. Continue with PTX JIT and mixed fatbins, [device globals](tests/device_globals/README.md), generic shared/local addresses, streams, events and CUDA Graph replay. Run the ported GPU fixtures with `make -C cuda test`, compare math and cuDNN outputs with reference values, and rerun the hardware suite on the verified `sm_86` configuration. Test the extracted package against the new GPU before publishing. Report application-level results, such as a [llama.cpp run](tests/ggml-graph/README.md), with the backend and GPU offload visible in the logs.

Include the board and driver identity, SDK source SHA, compiler version and target flags, cubin SHA-256, exact command, and the first failing test or the resulting numerical output in a community report. Use System Information to record the board identity and the NVK and CUDA test logs to document execution.

## Example: RTX 4060 Ti (`sm_89`)

The RTX 4060 Ti is an Ada GPU with CUDA compute capability 8.9. In the example above, CUDA Toolkit 12.9 uses `TARGET=sm_89` to produce `vector_add.sm_89.cubin`. For PTX use `compute_89`. NVIDIA NVRTC 12.9 on the Intel macOS SDK also produces the native `sm_89` ELF image when called with `--gpu-architecture=sm_89`. The expected probe result on a ported RTX 4060 Ti is `Compute capability: 8.9`. A verified RTX 4060 Ti macOS SDK package requires successful driver and hardware acceptance on that card. See the [NVIDIA GPU table](https://developer.nvidia.com/cuda/gpus).

## 简体中文

本 SDK 通过 NVK Vulkan 渲染器和对应的 macOS 内核驱动执行 CUDA kernel。[兼容性矩阵](COMPATIBILITY.md)记录的是 RTX 3080（`sm_86`）真机结果。扩展显卡支持需要先打通驱动，再让 SDK 识别新目标架构、加载对应的 GPU 代码并完成真机验收。

### 移植现有 SDK

先用 [NVIDIA 显卡计算能力表](https://developer.nvidia.com/cuda/gpus)确定板卡架构，再用 `nvcc --list-gpu-code` 确认工具链支持的原生目标。同一 SM 的新板卡优先验证驱动和现有内核，新 SM 还需要扩展加载器及内核包。编译和验收时都把上方命令中的 `TARGET` 设为待测板卡的目标，`CUBIN` 会跟随目标生成文件名。

1. **确认板卡和驱动。** 记录 PCI 设备与子系统 ID、macOS 构建号、内核驱动和 NVK 渲染器版本。确认 Vulkan 可以枚举目标显卡，具有计算队列、buffer device address 和 `VK_NVX_binary_import`，并能导入及启动 cubin。芯片初始化失败时先修驱动或渲染器。检查[渲染器补丁](renderer/nvk-module-globals.patch)中的模块全局变量及共享、局部地址空间设置。
2. **从实际设备选择目标架构。** 在 [`device_info.c`](device_info.c) 扩展已核验 PCI ID 的映射，并核对 Driver 和 Runtime 报告的计算能力、显存和启动限制。同为 `sm_86` 的板卡有机会复用内核，仍需逐卡验收。新增 `sm_89` 时，应让设备查询、加载器、JIT 和库内核共用明确的目标。
3. **更新加载器和 JIT。** 检查 [cubin ELF](cubin_elf.h)、[fatbin](fatbin_image.c)、[PTX 加载](ptx_loader.c)、[Driver 链接](driver_link.c)和 [nvJitLink 工具](kernels/ptxjit.c)中的 `sm_86` 限定。按 ELF ABI 读取物理 SM，测试混合 fatbin 选择、PTX 编译和不兼容镜像的报错。NVIDIA 官方 CUDA 可在 Ada 上运行兼容的 `sm_86` cubin，本项目需要在 NVK 上单独验证导入与执行。
4. **重建并验收库内核和安装包。** 先用 `make -C cuda probe` 确认设备名称和计算能力，再用文件和内存两种方式加载对应的 `vector_add` cubin，核对计算结果和缓冲区边界。继续验证模块全局变量、共享及局部地址、流、事件和 CUDA Graph，逐库核对 cuBLAS、cuDNN 等输出。同步更新[构建](Makefile)和[打包脚本](package-sdk.sh)里的内核选择、架构标识和校验和，在目标显卡上验证解包后的 SDK，并在 RTX 3080 上跑回归。

提交社区测试结果时，请附板卡和驱动版本、SDK 提交 SHA、编译器版本、目标参数、cubin 的 SHA-256、复现命令以及具体报错或数值结果。系统信息里的显卡名称可以用于记录板卡，发布支持范围以真机执行和数值测试为准。

### 示例：RTX 4060 Ti 怎么获取 `sm_89`

RTX 4060 Ti 属于 Ada，CUDA 计算能力是 8.9。`sm_89` 是原生 GPU 代码的编译目标，`compute_89` 用于生成 PTX。在装有 NVIDIA CUDA Toolkit 12.9 的 Linux 上，从仓库根目录运行上面的测试内核构建命令，设置 `TARGET=sm_89` 即可生成 `vector_add.sm_89.cubin`。编译本身无需显卡。Intel macOS SDK 也已用 NVIDIA NVRTC 12.9 验证 `--gpu-architecture=sm_89` 可以通过 `nvrtcGetCUBIN` 取出原生二进制。目前 SDK 的真机支持以兼容性矩阵为准，RTX 4060 Ti 需要通过本指南的真机验收后才能提供对应安装包。
