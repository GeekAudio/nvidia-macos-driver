# 开发 Hackintosh-cuda 推理运行环境

[English](README.md)

Hackintosh-cuda 为 Intel x86-64 macOS 适配本地大模型推理所需的 CUDA 路径。
开发聚焦显卡兼容、数值正确性、显存占用和推理性能。使用发布版 llama.cpp
运行本地模型可参考[安装指南](inference/README.md#简体中文)和
[支持的配置](INFERENCE-COMPATIBILITY.md#简体中文)。

项目开发和发布范围均为推理。历史框架移植、梯度测试及通用 SDK 探针见
[实验归档](experiments/README.md#简体中文)。

## 环境要求

- Intel x86-64 macOS 和 Xcode 命令行工具。
- 可用的 [NVIDIA macOS 驱动](https://github.com/GeekAudio/nvidia-macos-driver)
  和 NVK 渲染器。渲染器须提供 NVIDIA 计算队列、缓冲区设备地址及
  `VK_NVX_binary_import`。已验证板卡和系统版本见兼容列表。
- Khronos Vulkan-Headers。将 `VULKAN_HEADERS` 指向检出的 `include` 目录，
  默认使用 `~/Vulkan-Headers/include`。

SDK 优先加载随包附带的 `renderer/libvulkan_nouveau.dylib`，其次使用
`/Library/GPUBundles/nvmtl/libvulkan_nouveau.dylib`。可以通过
`CUDA_VK_ICD_LIBRARY` 为单个进程指定渲染器。
[渲染器补丁](renderer/nvk-module-globals.patch)提供已验证推理后端所需的设备全局
符号，以及 SM86 通用寻址所需的共享和局部地址窗口。

## 构建与运行

在仓库根目录构建向量探针，并在已发布支持的 RTX 3080 配置上检查 Driver 加载与执行。

```sh
make -C cuda build/vector_add
cuda/build/vector_add --probe
cuda/build/vector_add cuda/kernels/vector_add.sm_86.cubin
cuda/build/vector_add --memory cuda/kernels/vector_add.sm_86.cubin
```

默认构建目录为 `cuda/build`。测试使用仓库中预编译的 cubin，因此无需额外安装
NVIDIA 编译器。适配其他架构时，按[显卡移植指南](GPU-PORTING.md#简体中文)
选择对应设备镜像。

更改推理行为后，按影响范围验证[设备全局符号](tests/device_globals/README.zh-CN.md)
和 [llama.cpp CUDA 后端](tests/ggml-graph/README.zh-CN.md)。
[推理 API 验收](COMPATIBILITY.zh-CN.md)列出了需要记录的显卡验证结果。

## 运行时编译 CUDA C

在开发 SDK 中运行 `bin/cache-nvrtc`，准备 NVIDIA NVRTC 12.9.86 编译进程的输入。
离线环境可以使用 `bin/cache-nvrtc --wheel /path/to/wheel.whl`。
脚本会验证 wheel 及解出的文件。NVIDIA 编译器从用户缓存加载，可用
`NVK_CUDA_LIBNVRTC` 和 `NVK_CUDA_NVRTC_BUILTINS` 指定其他缓存的绝对路径。

先调用 `nvrtcGetSupportedArchs` 查询编译器支持的架构。向
`nvrtcCompileProgram` 传入 `--gpu-architecture=sm_86`，再调用
`nvrtcGetCUBINSize` 和 `nvrtcGetCUBIN` 取得本机指令镜像。生成 PTX 时使用虚拟目标
`compute_86`，并用 `nvrtcGetPTXSize` 和 `nvrtcGetPTX` 取得输出。已验证配置上的
Driver PTX 加载依赖单独缓存的 nvJitLink。编译输出和显卡执行是两项独立验收。

## 构建推理发布包

将通过真机验证的开发 SDK 和 llama.cpp 构建产物交给
[推理打包脚本](inference/package.sh)。输入依次为 SDK 目录、已准备好的 llama.cpp
目录、发布版本和输出目录。可选的第五个参数为 Blackwell `sm_120` 配置目录。`bin/` 放入
`KERNEL_SM=120` 的 Driver、Runtime、cuBLAS 和 cuBLASLt 库、`vector_add` 和
严格链接后的 `sm_120` `libggml-cuda.dylib`，同架构镜像放入 `cuda/kernels/`。
`VERSION` 记录 `target=sm_120`、匹配 SDK 的 `source_commit`、
`llama_tools_commit=08dc1cea` 与 `cuda_graphs=enabled`，并用 `SHA256SUMS`
校验配置目录。启动器为已映射的 Blackwell 显卡选用系统 NVK，为 RTX 3080 选用包内 NVK。
[llama.cpp 构建与验收指南](tests/ggml-graph/README.zh-CN.md)
说明如何准备并验证这些输入。发布前需解压检查推理包，并运行一套整模型推理。

`package-sdk.sh` 用于组装构建和回归所需的开发 SDK。实验命令见
[开发 SDK 回归记录中文版](experiments/SDK-REGRESSION.zh-CN.txt)。
