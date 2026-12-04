# Hackintosh-cuda

[English](#english) · [简体中文](#简体中文)

## English

Hackintosh-cuda is an experimental CUDA and cuDNN compatibility SDK for Intel x86-64 macOS. Native macOS applications call CUDA-compatible APIs through Mach-O libraries, and NVK executes compatible `sm_86` kernels on NVIDIA hardware. The verified GPU is the GeForce RTX 3080 (GA102).

### Verified support

| Component | Verified scope |
| --- | --- |
| CUDA Driver and Runtime | Pitched 2D and 3D byte fills, 1D and pitched 2D 16-bit and 32-bit device fills, asynchronous kernel launches, packed Driver kernel parameters, Driver and Runtime kernel-node parameter queries and source-graph updates, stream ID and device queries, events, CUDA Graph capture and replay, capture into existing graphs, explicit kernel nodes and packed executable updates, capture dependency updates, root queries, typed graph memset nodes and executable updates, compressed and uncompressed `sm_86` fatbins, CUDA 12 library and kernel handles, module function enumeration, cross-module device calls, and queries and copies for `__device__` and `__constant__` symbols. |
| CUDA libraries and compilation | Selected cuBLAS, cuBLASLt, cuFFT, cuRAND, cuSOLVER and cuSPARSE APIs, including strided batched GEMV in four precisions and 64-bit cuFFT planning for rank-1 strided batches, rank-2 and rank-3 strided FP32/FP64 complex transforms, and packed real transforms including rank-3 in-place execution with padded rows. cuFFT estimates workspace for supported layouts without GPU initialization. NVRTC, nvJitLink and NVVM compile or link GPU code for the RTX 3080. PTX JIT can return verbose compiler logs and preserve debug and line information in compiled cubins. NVRTC supports compilation callbacks and in-flight cancellation. |
| cuDNN 9.28.1 compatibility | Selected legacy and Backend C operations, including convolution, normalization, pooling, attention, recurrent networks and CTC. Rank-4 legacy BatchNorm inference supports FP16 data with FP32 parameters and BF16 data with BF16 parameters. SDPA supports broadcast additive bias, per-head attention sinks, and CUDA Graph replay. Legacy AddTensor supports FP16 and BF16 broadcast addition, and ReduceTensor supports mixed FP16/FP32 storage with FP32 compute. Backend graph ADD, MUL, MIN, and MAX reductions support FP16 and BF16 inputs with FP32 compute and output. Rank-4 BatchNorm training supports FP32, FP16 and BF16 data with FP32 affine parameters and statistics. FP32 divisive normalization supports forward evaluation and both input and mean gradients. Check supported operations, data types and layouts in the compatibility matrix. |
| CUPTI Activity | Driver and Runtime kernel launch records and context-scoped Kernel9 records on RTX 3080. Activity callbacks deliver correlated launch and GPU execution records. |
| llama.cpp | Qwen3-8B Q4_K_M offloads all 37 layers to the RTX 3080 through the CUDA backend. With CUDA Graphs enabled, the test runs produced the same generated text as their graph-disabled controls in English and Chinese. |
| PyTorch 2.8 | Python `torch.cuda` initializes the RTX 3080 and runs vector arithmetic, automatic differentiation, cross-stream events and CUDA Graph replay. Hardware tests cover classic cuBLAS matrix multiplication and gradients from two host threads, real and complex LU solves and gradients, selected SVD operations, and FP32 cuDNN convolution training and FP32/FP16 batch normalization training with FP32 parameters and statistics. The optional PyTorch patch also enables rank-4 BF16 BatchNorm training through cuDNN with FP32 affine tensors. FP16/BF16 attention runs through cuDNN and PyTorch's math backend. The cuDNN path supports causal attention, noncausal additive and boolean masks, fully masked query rows, and dropout training with CUDA Graph replay. |

Host threads can share the CUDA primary context and submit work through the Driver and Runtime APIs. Each thread has its own current-context stack and per-thread default stream. `cudaInitDevice` initializes the primary context without binding it. `cudaSetDevice` makes it current.

[Compatibility matrix and hardware evidence](cuda/COMPATIBILITY.md) · [GPU architecture porting and RTX 4060 Ti](cuda/GPU-PORTING.md) · [llama.cpp build and GPU test](cuda/tests/ggml-graph/README.md)

### Build and test

Use Intel x86-64 macOS, Xcode Command Line Tools, Python 3 and Khronos Vulkan-Headers. GPU tests also require an NVK driver exposing `VK_NVX_binary_import` and compatible NVIDIA hardware. The repository includes prebuilt `sm_86` test kernels.

```sh
git clone https://github.com/GeekAudio/Hackintosh-cuda.git
cd Hackintosh-cuda
git clone --depth 1 https://github.com/KhronosGroup/Vulkan-Headers.git cuda/build/Vulkan-Headers
export VULKAN_HEADERS="$PWD/cuda/build/Vulkan-Headers/include"
make -C cuda
make -C cuda probe
make -C cuda test
```

The module-global symbol tests require the patched NVK renderer. Point `CUDA_VK_ICD_LIBRARY` to the absolute path of the renderer dylib.

[SDK guide](cuda/README.md) · [NVK driver](https://github.com/GeekAudio/nvidia-macos-driver) · [Renderer patch](cuda/renderer/nvk-module-globals.patch) · [Device-symbol tests](cuda/tests/device_globals/README.md)

### Source and licensing

`cuda/` contains the compatibility libraries, headers, device images and regression tests. `dlss/` contains the compiler workers' ELF loader and Linux C library adapters and the [Zstandard decoder](dlss/zstd/LICENSE).

[License](LICENSE) · [Third-party notices](NOTICE)

## 简体中文

Hackintosh-cuda 是面向 Intel x86-64 macOS 的实验性 CUDA 和 cuDNN 兼容 SDK。macOS 原生应用通过 Mach-O 动态库调用 CUDA 兼容接口，NVK 负责在 NVIDIA 显卡上执行兼容的 `sm_86` 内核。真机验收使用 GeForce RTX 3080（GA102）。

### 已验证范围

| 组件 | 已验证范围 |
| --- | --- |
| CUDA Driver 和 Runtime | 带行距的二维、三维字节填充，一维和带行距的二维 16 位、32 位显存填充，异步内核启动、Driver 打包参数、Driver 和 Runtime 源图内核节点参数读写、流 ID 和所属设备查询、事件、CUDA Graph 捕获和回放、向已有图追加捕获、显式创建内核节点及执行实例的打包参数更新、捕获依赖更新、根节点查询、类型化图填充节点和执行实例更新、压缩和未压缩的 `sm_86` fatbin、CUDA 12 库和内核句柄、模块函数枚举、跨模块设备函数调用，以及 `__device__` 和 `__constant__` 符号查询和拷贝。 |
| CUDA 计算库与编译 | 支持部分 cuBLAS、cuBLASLt、cuFFT、cuRAND、cuSOLVER 和 cuSPARSE 接口，包括四种精度的跨步批量 GEMV，以及 64 位 cuFFT 计划接口，覆盖一维跨步批次、二维和三维 FP32/FP64 跨步复数变换及紧凑实数变换，三维实数变换支持按行填充的原地布局。cuFFT 可在无需初始化 GPU 的情况下估算已支持布局的工作区。NVRTC、nvJitLink 和 NVVM 可编译或链接供 RTX 3080 执行的 GPU 代码。PTX 即时编译可返回详细编译日志，并在 CUBIN 中保留调试和行号信息。NVRTC 支持编译回调和中途取消。 |
| cuDNN 9.28.1 兼容接口 | 支持部分传统和 Backend C 运算，包括卷积、归一化、池化、注意力、循环神经网络和 CTC。四维传统批归一化推理支持 FP16 数据配 FP32 参数，以及 BF16 数据配 BF16 参数。SDPA 支持广播加性偏置、逐头 attention sink 和 CUDA Graph 回放。传统 AddTensor 支持 FP16 和 BF16 广播加法。ReduceTensor 支持混合 FP16／FP32 存储和 FP32 计算。Backend 图的 ADD、MUL、MIN 和 MAX 归约支持 FP16 和 BF16 输入，计算和输出使用 FP32。四维批归一化训练支持 FP32、FP16 和 BF16 数据，仿射参数和统计量使用 FP32。FP32 除法归一化支持前向计算、输入梯度和均值梯度。具体运算、数据类型和布局见兼容性矩阵。 |
| CUPTI Activity | RTX 3080 上的 Driver、Runtime 内核启动记录和指定上下文的 Kernel9 记录。通过 Activity 回调交付并关联 API 启动和 GPU 执行记录。 |
| llama.cpp | Qwen3-8B Q4_K_M 通过 CUDA 后端将全部 37 层卸载到 RTX 3080。中文和英文用例开启 CUDA Graph 后，生成文本与各自关闭 CUDA Graph 时一致。 |
| PyTorch 2.8 | Python `torch.cuda` 可在 RTX 3080 上初始化并执行向量运算、自动求导、跨流事件和 CUDA Graph 回放。真机验收覆盖双宿主线程的经典 cuBLAS 矩阵乘法及梯度、实数与复数 LU 求解及梯度、部分 SVD 运算和 FP32 cuDNN 卷积训练和 FP32／FP16 批归一化训练。批归一化的参数和统计量使用 FP32。应用可选 PyTorch 补丁后，四维 BF16 批归一化训练可通过 cuDNN 执行，仿射参数使用 FP32。FP16/BF16 注意力可使用 cuDNN 或 PyTorch 数学后端。cuDNN 路径支持因果注意力、非因果加性掩码和布尔掩码、完全遮蔽的查询行，以及带 CUDA Graph 回放的 dropout 训练。 |

多个宿主线程可共享 CUDA 主上下文，并通过 Driver 和 Runtime 接口提交运算。各线程拥有独立的当前上下文栈与默认流。`cudaInitDevice` 初始化主上下文，`cudaSetDevice` 将其绑定为当前上下文。

[兼容性矩阵与真机证据](cuda/COMPATIBILITY.md) · [显卡移植与 RTX 4060 Ti](cuda/GPU-PORTING.md) · [llama.cpp 构建与显卡验证](cuda/tests/ggml-graph/README.md)

### 构建与测试

需要 Intel x86-64 macOS、Xcode 命令行工具、Python 3 和 Khronos Vulkan-Headers。显卡测试还需要提供 `VK_NVX_binary_import` 的 NVK 驱动和兼容的 NVIDIA 显卡。仓库附带预编译的 `sm_86` 测试内核。

```sh
git clone https://github.com/GeekAudio/Hackintosh-cuda.git
cd Hackintosh-cuda
git clone --depth 1 https://github.com/KhronosGroup/Vulkan-Headers.git cuda/build/Vulkan-Headers
export VULKAN_HEADERS="$PWD/cuda/build/Vulkan-Headers/include"
make -C cuda
make -C cuda probe
make -C cuda test
```

设备模块全局符号测试需要应用补丁构建的 NVK 渲染器。通过 `CUDA_VK_ICD_LIBRARY` 指定渲染器动态库的绝对路径。

[SDK 指南](cuda/README.md) · [NVK 驱动](https://github.com/GeekAudio/nvidia-macos-driver) · [渲染器补丁](cuda/renderer/nvk-module-globals.patch) · [设备符号测试](cuda/tests/device_globals/README.md)

### 源码与许可

`cuda/` 包含兼容库、头文件、设备镜像和回归测试。`dlss/` 包含 CUDA 编译服务使用的 ELF 加载器、Linux C 库适配代码，以及 [Zstandard 解码器](dlss/zstd/LICENSE)。

[项目许可](LICENSE) · [第三方声明](NOTICE)
