# Hackintosh-cude

面向 Intel macOS 的实验性 CUDA 和 cuDNN 兼容 SDK。应用通过 Mach-O 动态库调用已实现的 CUDA API，`sm_86` 内核通过 NVK 在 NVIDIA GPU 上执行。当前硬件验收使用 RTX 3080（GA102）。

Experimental CUDA and cuDNN compatibility SDK for Intel macOS with NVIDIA `sm_86` GPUs. GPU kernels run through the NVK renderer.

## 当前支持

- CUDA Driver、Runtime、显存、流、事件、CUDA Graph 与 `sm_86` 内核加载和执行。
- cuBLAS、cuBLASLt、cuDNN、cuFFT、cuRAND、cuSPARSE、cuSOLVER、NVRTC、NVVM 和 nvJitLink 的部分接口。可用数据类型、算法和 ABI 范围见 [兼容性矩阵](cuda/COMPATIBILITY.md)。
- llama.cpp CUDA 后端已在 RTX 3080 上运行 Qwen3-8B。37 层全部卸载到 GPU，中文和英文测试均通过 CUDA Graph 回放对照。
- PyTorch 2.8 已验证 CMake 配置、两个真实 CUDA 编译单元及前向和反向测试。完整 Python 包仍在验证。

## 构建与验证

需要 Intel x86-64 macOS、Xcode 命令行工具、支持 `VK_NVX_binary_import` 的 NVK 驱动，以及 Khronos Vulkan-Headers。默认从 `~/Vulkan-Headers/include` 读取头文件，也可以通过 `VULKAN_HEADERS` 指定。仓库附带 `sm_86` 测试内核。

```sh
git clone https://github.com/GeekAudio/Hackintosh-cude.git
cd Hackintosh-cude
make -C cuda
make -C cuda probe
make -C cuda test
```

构建选项、本地 SDK 打包、框架接入方式和测试命令见 [CUDA SDK 指南](cuda/README.md)。NVK 驱动的安装和源代码见 [GeekAudio/nvidia-macos-driver](https://github.com/GeekAudio/nvidia-macos-driver)。

## 源码与许可

`cuda/` 包含兼容库、头文件、设备内核及回归测试。`dlss/` 下保留编译器适配器使用的 ELF 加载代码。公开 `main` 按本机验收进度更新，提交中的 `CUDA-Source-Commit` 记录 SDK 的源码版本。许可与第三方声明见 [LICENSE](LICENSE) 和 [NOTICE](NOTICE)。
