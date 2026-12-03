# Hackintosh-cuda

面向 Intel x86-64 macOS 的实验性 CUDA／cuDNN 兼容 SDK。原生 macOS 应用通过 Mach-O 动态库调用 CUDA 兼容接口，`sm_86` 内核通过 NVK 在 NVIDIA GPU 上执行。当前硬件验收使用 RTX 3080（GA102）。

Experimental CUDA and cuDNN compatibility SDK for Intel macOS with NVIDIA `sm_86` GPUs. GPU kernels run through the NVK renderer.

## 当前兼容范围

| 组件 | 已验证范围 |
| --- | --- |
| CUDA Driver／Runtime | 显存、流、事件、CUDA 7／11 主上下文标志与释放接口、CUDA Graph 捕获／回放、图节点删除、可执行图的内核／内存节点启停及事件更新及同一上下文内的异签名内核替换、源图与可执行图的子图参数更新、子图嵌套、克隆与 DOT 导出、`sm_86` 内核加载、跨模块设备函数调用，以及 `__device__`／`__constant__` 符号查询和拷贝。符号回归覆盖传统默认流与每线程默认流。 |
| cuDNN 9.28.1 | 公开 C API 导出 **237 / 239**，剩余 DivNorm 前向与反向。RTX 3080 已验证 FP32 折叠卷积描述符和二维 FFT 反向卷积、FP32／FP64／FP16／BF16 FFT 因果一维卷积前向和 FP32 反向、FP32 长 FFT 前后向、传统 FusedOps 的 FP32 BN 推理统计合成、传统 MHA 的 FP32 推理及单 beam 下带 Q/K/V 投影的训练，以及 FP32 TANH RNN 和 LSTM 推理与训练、动态编译的 FP32 TANH 推理、GNN、CTC 和二维 Spatial Transformer 的部分配置。具体范围见兼容性矩阵。 |
| CUDA 数学库与编译接口 | 已验证 cuBLAS FP64 与 C32／C64 GEMM、跨步批处理、复数点积和 GEMV、实数与复数 TRSM，以及四种精度的批量 LU、QR 和最小二乘，cuSOLVER 实数和复数 QR（含通用接口、显式 Q 构造以及应用 Q）、LU、Cholesky（含批量接口）和四种精度的对称／厄米特征分解（含 `Xsyevd`、Jacobi 和批量接口），以及四种精度的 `gesvd`、`gesvdaStridedBatched`、`sytrf` 与 `Xsytrs`，cuFFT Xt 单设备 FP32／FP64 变换，以及 cuSPARSE CSRGEAM2、四种精度的 BSRMM 与 BSRMV、四种精度的 BSRsv2 与 BSRSM2、SDDMM、SpSM、CSR／COO 稳定排序和 COO 转 CSR 行偏移。另有 cuBLASLt、cuRAND、NVRTC、NVVM 和 nvJitLink 的部分接口。 |
| llama.cpp | Qwen3-8B Q4_K_M 的 **37 / 37 层**在 RTX 3080 上运行。中文和英文测试分别完成 81 和 69 次 CUDA Graph 启动，生成文本与各自关闭 CUDA Graph 的对照一致。 |
| PyTorch 2.8 | Apple Clang 与 CUDA 宿主对象的 `TensorBase` ABI 已比对通过。CMake 可构建 Mach-O CUDA 可执行文件、动态库和 bundle，cuDNN 探针在 RTX 3080 上通过。已验证部分 ATen 前向和反向运算。固定 348 个目标文件的链接对照确认 BSRSM2 消除了所有 cuSPARSE 缺口。四种精度的 `sytrf`、`Xsytrs` 及工作区查询再消除 10 个 cuSOLVER 缺口，总数从 31 降至 21，全部属于 `gesvdj` 系列。完整 `libtorch_cuda` 链接和 Python `torch.cuda` 仍在推进。 |

[兼容性矩阵与硬件证据](cuda/COMPATIBILITY.md) · [设备符号测试](cuda/tests/device_globals/README.md) · [llama.cpp 构建与验证](cuda/tests/ggml-graph/README.md)

## 构建与验证

需要 Intel x86-64 macOS、Xcode 命令行工具、Python 3 和 Khronos Vulkan-Headers。GPU 测试需要支持 `VK_NVX_binary_import` 的 NVK 驱动与兼容的 NVIDIA GPU。仓库附带 `sm_86` 测试内核。

```sh
git clone https://github.com/GeekAudio/Hackintosh-cuda.git
cd Hackintosh-cuda
git clone --depth 1 https://github.com/KhronosGroup/Vulkan-Headers.git cuda/build/Vulkan-Headers
export VULKAN_HEADERS="$PWD/cuda/build/Vulkan-Headers/include"
make -C cuda
make -C cuda probe
make -C cuda test
```

设备全局符号需要应用本仓库补丁构建的 NVK 渲染器。通过 `CUDA_VK_ICD_LIBRARY` 指定其动态库的绝对路径。安装驱动、构建渲染器和打包 SDK 的步骤见下列文档。

[NVK 驱动](https://github.com/GeekAudio/nvidia-macos-driver) · [NVK 渲染器补丁](cuda/renderer/nvk-module-globals.patch) · [CUDA SDK 指南](cuda/README.md)

## 源码与许可

`cuda/` 包含兼容库源码、头文件、设备内核、必要的测试镜像和回归测试。`dlss/` 中的 ELF 加载与 libc 适配代码供 CUDA 编译器适配器使用。已验证跨 ELF 模块的线程局部存储和 Linux pthread 属性布局，以及 NVRTC、nvJitLink 与 Numba 的 RTX 回归。原厂 cuDNN 9.28.1 的 LRN 描述符已通过创建、设置和销毁，原厂 Runtime 的设备枚举仍在推进。公开 `main` 在每轮本机部署和硬件验收通过后同步，提交中的 `CUDA-Source-Commit` 记录验收所用的源码版本。

[项目许可](LICENSE) · [第三方声明](NOTICE)
