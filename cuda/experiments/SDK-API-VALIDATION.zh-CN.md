<a id="cuda-compatibility-status"></a>
# 历史 CUDA SDK API 兼容性与测试记录

[English](SDK-API-VALIDATION.md)

本页为历史开发参考，适用范围见[实验索引](README.md#简体中文)。

公开发布的运行环境支持本地大模型推理。本报告记录开发 SDK 的 API 测试，
包括历史训练实验。正式发布支持范围见[推理兼容性](../INFERENCE-COMPATIBILITY.md#简体中文)。

此实验 SDK 通过项目的 NVK Vulkan 驱动提供有限的 CUDA 兼容接口。
本页记录的硬件证据来自配备 GeForce RTX 3080（`sm_86`）的 Intel x86-64 macOS
26.7.4 环境。其他 macOS 版本、Apple Silicon、其他 GPU 厂商和其他 NVIDIA 架构
均无本页对应的验证结果。

NVIDIA 以 CUDA 10.2 作为最后支持 macOS 目标的 CUDA Toolkit 版本。同时提供 macOS
主机版 Nsight Systems 和 Nsight Compute，以查看报告并分析受支持的远程目标。
本 SDK 在 macOS 工具链上构建主机库，并通过 NVK 运行 CUDA 设备镜像。
[CUDA 10.2 发布说明](https://docs.nvidia.com/cuda/archive/10.2/cuda-toolkit-release-notes/index.html) · [CUDA 13.4 macOS 主机工具](https://developer.nvidia.com/nvidia-cuda-toolkit-13_4_0-developer-tools-mac-hosts)

<a id="implemented-interface"></a>
## 已实现的接口

| 构成部分 | 目前范围 | 限制 |
| --- | --- | --- |
| GPU 和设备镜像 | NVK 导入兼容 CUDA ELF 穿透 `VK_NVX_binary_import` 检查的测试镜像目标 `sm_86` . | 只有 RTX 3080 `sm_86` 路径才经过硬件测试。 此 Vulkan 扩展未被批准，且 Cubain 兼容性是镜像、 NVK 构建和 GPU 所特有。 |
| CUDA Driver API ( `libcuda_nvk.dylib` ) | 设备查询和 UUID, 一个有支持的排程标记加上重计设备主上下文的清晰上下文，当前文字堆叠 push/pop, `cuCtxGetId`, 版本为 Driver / Runtime 查询，通过三个 ABIs 创建普通上下文，都为 `cuStreamGetCtx` ABIs, 元数据支持 `cuFuncGetAttribute`, module/function 查看，内存操作，以及使用 `kernelParams` 的内核启动。明确的流会自动提交；事件跟踪顺序和完成，并可以记录 GPU 时间戳。 报告的 SM 计数来自 Vulkan `VK_NV_shader_sm_builtins` , 如果有的话；支持 PCI bus- ID lookup/roundtrip。 见 [`cuda_subset.h`](../cuda_subset.h)。 | 主机线索可以共享主上下文并同时发布 Driver 调用。 它们保持单独的当前文本堆放和每行默认流。 流、 事件和上下文同步发布 Driver 状态，等待 GPU 栅栏。 一个明确的上下文可以与主上下文同时存在。 函数属性需要支持的 Cubain 元数据和设备限制证据；无法使用的字段返回 `CUDA_ERROR_NOT_SUPPORTED`。如果 Vulkan 无法建立 SM 计数，Driver 属性是无支持的，Runtime `multiProcessorCount` 属性是零。 `cuCtxDestroy_v2` 摧毁了明确的上下文；主上下文标记和发布支持范围 CUDA 7 和 CUDA 11 ABIs。 CUDA 7 标数拒绝一个活动环境，而最后的 CUDA 7 释放则破坏上下文，即使它是当前。CUDA 11 发布让当前上下文保持活动，直到它被清除或切换。 所有流都共享一个硬件队列。Pinned-host 分配支持默认、portable 和 mapped 标志，映射别名已由 GPU 回归验证。Write-combined 模式仍未实现。这不是完整的 Driver API。 |
| CUDA Runtime API ( `libcudart_nvk.dylib` ) | 基本设备 selection/query、 装置和定点主机 allocation/free、 同步和非同步副本，包括 2D 列副本、 字节间距、 同步、 错误查询、 已注册的预建fatbin桶的主机启动根、 `cudaLaunchKernelExC` 和 `cudaFuncGetAttributes`。 `cudaGetDeviceProperties_v2` 使用 CUDA 12.9 x86-64 `cudaDeviceProp` ABI (1032 字节、 8-byte 对齐) ; 选定字段被覆盖，包括 Vulkan - 已报告的 SM 计数，没有固定值的字段为 0。选择 `cudaDeviceGetAttribute` 值、 PCI 总线- ID 圆柱、 指针分类和 CUDA Graph抓取状态查询都可以使用。 `cudaMemGetInfo` 查询在显示扩展的装置上以Vulkan 堆积 budget/usage 至 `VK_EXT_memory_budget` 进行。 | Lazy Runtime 初始化保留并设定主上下文；Runtime 引用通常持续到进程寿命期间。 Runtime 在 `cuCtxSetCurrent(NULL)` 之后重新使用留存的控点，如果外部释放使操作无效，则重新获取主上下文。 入点解决者选择 `cuStreamGetCtx` ABI 的两条参数，用于 12.5 之前的CUDA API 版本请求和 12.5 之后的 `cuStreamGetCtx_v2` ABI 的三条参数 ; 绿色环境不支持。`cudaLaunchKernelExC` 不接受属性或 `cudaLaunchAttributeIgnore` ; 其他已知的启动属性返回 `cudaErrorNotSupported` 和未知的 IDs 无效。 Runtime 函数属性以元数据支持的总和 Driver 查询，且当所需的字段无法使用时可能失败。 明确流支持内核、 设备副本、 字节填充、 事件记录、 依赖性等待和完成查询。 可打印 HtoD 使用后端配置；可打印的 DtoH 在返回前完成。 点点名 - 主机传输是无常的。CUDA 图捕获内核，支持非同步副本和填充，以及记录为 CUDA 事件的附属关系。 如果缺少 Vulkan 记忆预算扩展名，`cudaMemGetInfo` 无法使用。 |
| PTX, fatbin桶和小白鼠 | `cuModuleLoad` 接受 Cubin、 Fatbin 和 PTX 文件。 `cuModuleLoadData` 和 `cuModuleLoadDataEx` 接受原始fatbinbin 和 v1 编译器包装。 Runtime 注册使用同一包装器。 支持的条目包括 plain、 raw-LZ4 和 Z标准 sm_86 cubins 以及兼容的 64-bit PTX。 模块和 Driver / Runtime 库 PTX 装入 nvJitLink 前调试和线程信息标记。Driver 链接器、 模块装载器和 Driver / Runtime 库装载器接受 PTX 输入的全线登记限制。 Driver 链接也可以生成调试信息。 CUDA 12.9 将线程信息作为编译器选项处理。 | PTX JIT 需要侧车 `ptxjit` 助手和一个兼容的 x86-64 Linux `libnvJitLink.so.12`。 限值是 64 MiB PTX、 256 MB 输出和 60 秒。 原始 cubins 保存调试记录。 NVK 导入视图跳过不可装入的 NVIDIA 线表的重新定位。 RTX 3080 测试运行 JIT 内核，通过 Driver 和 Runtime 进行调试和线信息。 调试器整合仍然打开。Fatbin LTO-IR和每次进入PTXAS选项不属于这一覆盖范围。见[编译器支持](../kernels/README.md)。 |
| CUDA C++ / NVRTC | Mach-O 客户端将 CUDA C++ 源、 头文件、选项和名称表达式传送到 NVIDIA NVRTC 12.9.86. 用户可以查询编译器结构并检索 PTX、 CUBIN 或 LTO IR 设备，包括通过折旧的 NVVM 抓取器。 | 要求用户缓存中匹配 NVIDIA 编译器和内嵌器。 编译器广告 19 目标结构。 硬件执行已在 sm_86 上测试。 SDK 暴露了 OptiX IR 和 PCH 堆积查询。 在一个过程中核查了 Explicate PCH 工艺品的创建和再利用。 支持回调和飞行中取消。 供应商 PCH 寿命周期对等值在测试的再利用之后仍然打开。 |
| 连接 / nvJitLink 的设备 | macOS 客户端使用 CUDA 12.9 nvJitLink ABI 将单独编译的输入链接。 NVIDIA x86-64 原始链接器显示设备连接时间优化。 其输出 Cubain 可经由 CUDA Driver API 装入。 | 需要用户缓存中的 NVIDIA 12.9.86 链接。其他标题版本 ABIs 和输入格式需要单独覆盖。 |
| NVVM和Numba | Mach-O NVVM API 接收热心和懒惰的IR模块，进行校验，并返回 PTX 和通过公众的 C ABI 进行诊断。 Numba 0.59.1 使用此路径根据需要编译 `@cuda.jit` 设备代码。 | 选择Darwin LLVM 21 和 NVPTX 或 NVIDIA 原 Linux x86-64 libNVVM 12.9.86 , 由孤立的 ELF 工人完成。 两人都为 RTX 3080. 编译了一个 Python 内核。 双方都接受外部 NVIDIA libdevice。 Python 源的执行也需要外部 nvJitLink。 CUDA C++ 编集使用单独的 NVRTC 库。 其他 Python 框架需要单独验证。 |
| cuBLAS - 兼容的库(`libcublas_nvk.dylib`) | `cublasSgemm_v2`、`cublasGemmEx`、`cublasSgemmStridedBatched`和`cublasGemmStridedBatchedEx`使用共享的GEMM内核。 `GemmEx`接受 FP32、FP16或BF16输入存储，并使用`CUBLAS_COMPUTE_32F`、主机卡路里和默认算法；输出存储组合是有限的。 `cublasStrsmBatched`10支持 FP32 left/right、upper/lower、N/T/C、unit/non-unit解答 GPU - 居民指针阵列。 | 这是一个小的 cuBLAS 子集。 其它常规、 计算模式、 算法、 指针模式和一般库兼容性没有被执行。 |
| cuBLASLt - 兼容的库(`libcublasLt_nvk.dylib`) | 16 导出 cuBLASLt 控点，矩阵布局，matmul descriptors/preferences、 一位超常候选和矩阵乘法。 GEMM 路径使用专用 `sm_86` 镜像。 | A/B 必须共享 FP32、 FP16 或 BF16 类型；C/D 必须共享一个匹配 A/B 或 FP32 的类型。 它支持 FP32 compute/scale、 row/column-major 2D 版式、 转换、 分批和有文件记录的广播、 默认、 偏向、 ReLU、 GELU 及其偏差、 主机卡路里模式以及一个零工作区算法。其他 compute/scale 模式、 类型、 前言、 指针模式、 批量模式、 偏好和算法均不支持。 |
| cuDNN - 兼容的库(`libcudnn_nvk.dylib`) | 遗产 cuDNN 9 C子集用于 FP32 / FP16 / BF16 向前、向后数据、向后过滤和向后偏移， v7 算法查询和计时 FindEx ; FP32 / FP16 / BF16 Softmax forward/backward ; FP32 / FP16 / BF16 rank-4 和 rank-5 六种模式激活；FP32 / FP16 / BF16 2D 和 3D 集合 forward/backward ,并支持 rank-4/rank-5 FP32、FP16、BF16 批量归一化推理、训练、反向，以及使用 `CUDNN_BATCHNORM_OPS_BN` 的 BatchNorm Ex。 有限的后端 C 图形路径支持 Convolution, matmul, pointwise ADD , SUB , MUL , DIV , EXP , LOG , ABS , NEG , IDENTITY , SQRT , RSQRT , RECIPROCAL , MIN , MAX 和 ReLU , 2D 和 3D 重新标本的集合、批次正常化推理和训练 forward/backward , LayerNorm 和 RMSNorm 前向和后向，并统一 SDPA 前向和后向。 rank-4 或 rank-5 数据具有积极的不重叠的步进和打包 OIHW / OHWI 或 OIDHW / ODHWI 过滤器。 遗留描述符使用对称地划。 后端计划支持区分 pre/post 从 ARW 形状中绘制和推断组。 Matmul 支持 FP32 , FP16 或 BF16 带有匹配输入类型的存储， FP32 计算和匹配或 FP32 输出。它支持列 2 – 4, 行或列主控最后矩阵轴，有积极的不重叠步进和可选投法，并播放前导批次轴。 rank-3 通过 rank-5 产出，不重叠的长步、广播投入和独立 FP32 , FP16 或 BF16 存储。 二进制操作接受 FP32 主机卡路里。 后端 ADD , MIN ,并 MAX 接受削减 FP32 , FP16 ,并 BF16 输入 FP32 计算和输出。 虚拟减少输出使用图形工作区。 Heuristic A/INSTANT 和引擎索引 0 生成虚拟中间体、对齐工作区和变体包的计划。 | 后端 C 硬件检查覆盖了一个打碎的螺旋+bias + ReLU 图( 90 输出)、 独立的后向数据 ( 32 )、 后向过滤器 ( 54 )、 rank-2 matmul ( 4 )、 rank-3 broadcast/transposed/pitched matmul ( 8)、 rank-3 间断输出批次 ( 12 ) 和 rank-4 双轴广播 matmul+bias + ReLU ( 24 )。错误的 shapes/types、非零交织板、尺寸过低、别名、指针差错和对齐输出批次被拒绝。 NCHW/ NHWC 长步的RTX 3080 ReLU forward/backward测试通过了传统激活，alpha/beta、NAN政策、签署的零、零比塔纳恩目标、准确的内置别名和预写拒绝；CPU-参考值完全吻合。Sigmoid、tanh、剪辑的ReLU、ELU和Swish在下面传递了前向输出和梯度。 独立激活 IDENTITY 仍不支持，rank-4 和 rank-5 正步幅子集之外的布局仍待实现。 Matmul 使用有文件记录的布局和零板进行 FP32 计算；没有执行或建立动态形状、 仅运行的中间体、 其他引擎索引和完整的 cuDNN 训练生态系统。 |
| cuFFT - 兼容的库(`libcufft_nvk.dylib`) | FP32 / FP64 `cufftPlan1d`, `cufftPlan2d`, `cufftSetStream`, `cufftDestroy`, `cufftGetVersion`, `cufftGetProperty`, cuFFT 11.4.1 ABI, C2C/R2C/C2R 和 Z2Z/D2Z/Z2D 执行 APIs。 通过 512. 支持相毗连的批次、就地和离地变换，radix-2 长度，非功率的 DFT | 测试长度包括 1, 7, 15, 16, 511, 和 65,536. Radix-2 计划大小受设备配置、网格和 32-bit 内核索引限制。 FP64 RTX 3080 测试覆盖长度 7, 8 和 16 和在外的储存。 Rank-1 PlanMany 和 MakePlanMany 还使用铺设的分批布局。 Rank-2 复杂和真实的变换接受包装的批次 PlanMany , MakePlanMany 和 Plan2d. RTX 3080 测试覆盖奇数和偶数轴，包括精度和位置 FP32 带有加插行的真变形。 打包 rank-3 C2C, Z2Z, 以及就地和就地以外 FP32 和 FP64 实际转换支持调用器工作区 CUDA 镜像重放。 Rank-2 和 rank-3 C2C 和 Z2Z 任意的真变形进步和以上两条轴的非动力 512 保持开放。 [版本元数据测试](../tests/cufft_library_metadata.c) · [FP64 测试](../tests/fft_double.c) · [PlanMany 测试](../tests/fft_plan_many.c) |
| cuSOLVER - 兼容的库(`libcusolver_nvk.dylib`) | RTX 3080测试涵盖实数和复数的Cholesky、LU、QR、对称和Hermitian eigenpairs、遗留的S/D/C/Z `gesvd`, 以及被划过的`gesvda`。 | 遗留的 `gesvd` 支持 `0 <= n <= m`、 `m <= 32` 和 `n <= 16`。 它的 Jacobi 非聚合性诊断报告在 `rwork` 中存在 Gram 残留物。 Batched Clolesky 解答处理每个矩阵的右侧。 |
| cuSPARSE - 兼容的库(`libcusparse_nvk.dylib`) | 通用 FP32 和 FP64 CSR 和 CSC SpMV 和 SpMM。 每一个索引阵列都可以使用有符号的 32- 或 64-bit 存储。 支持零和一基指数、 主机端和设备端标量、 转换( 包括实际同质转换) 和零外部工作区。 SpMM 接受密集的行和列主操作，并使用可选的挂接、 平铺 CSR 和密密批次以及单吨输入广播。SpGEMM级将实际FP32/FP64 CSR输入到 CSR 输出中，并配有调用员提供的工作区。 | 原生 macOS 客户 NVIDIA cuSPARSE 12.5.10.65 和 CUDA 12.9 头 RTX 3080 测试包括数字结果、输出保护、拒绝的短输出或重叠输出以及事件定序的设备端标量。 散射使用原子，允许浮动点顺序变换。 |

<a id="cuda-application-paths-exercised-on-ga102"></a>
### 在 GA102 上运行的 CUDA 应用程序路径

| 应用程序的使用 | 硬件证据和限制 |
| --- | --- |
| 投影镜像和主机传输 | `cudaMallocPitch`, `cuMemAllocPitch_v2`, 以及字节方向的2D 副本，用于行划和内部指针。 注册的可播页内存被封住，并通过中转传输。 由映射的 Vulkan 缓冲支持的主机分配暴露了 GPU 地址，并和保护值一起通过了 257-element 内核。 |
| 流和设备选择 | 遗留和 perthread 默认串流在支持的上下文所有者线索内，与明确的流和活动一起操作。 PCI 设备对 RTX 3080 进行环切检查，Vulkan 阴影- SM 查询报告 68 SMs。 Runtime 单设备报告其对等、 管理模拟和合作启动能力限制。 |
| cuBLAS 把手和分批程序 | 处理数学模式和对齐用户工作区通过了公开的 API 测试。 `cublasGemmBatchedEx` 采用了 GPU - 居民指针阵列。 每通电话有三个不相连的矩阵通过 FP32、 FP16 和 BF16 , 并带有输出键和交叉事件。 `cublasSgemmBatched` 通过了 FP32 型路径。 `cublasStrsmBatched` 通过了 left/right × upper/lower × N/T/C × unit/non-unit 组合，共分三批，领先式和批次式保镖完好。 |
| 核心资源和占用情况 | 在 RTX 3080, 上，使用 164 登记册每条线的装载ggml 熔化内核报告384-thread CTA 限值。 使用测试将 93 组合与 CUDA 12.9 标头计算器和查询功能资源进行比较。 这将校验计算到的居住限值。 |
| CUDA C++汇编 | SDK 编译器包装器对主机和设备声明使用Darwin前端，LLVM ' s NVPTX 后端为 PTX , NVIDIA nvJitLink 和 sm_86 镜像使用 nvFatbin。在写入 Mach-O 对象之前，每个已注册的主机内核名称都对照 PTX 条目进行检查，并连接 Cubin。测试区分 `long` 和 `long long` 超载。此折叠件仍然不支持跨翻译单位连接的单独设备。 |

<a id="cufft-xt-and-caller-allocated-work-areas"></a>
### cuFFT Xt和调用员分配的工作区

`cufftXtMakePlanMany`0和`cufftXtExec`单设备使用现有的 FP32 / FP64 复合体和真实的 FFT 内核。 `cufftSetAutoAllocation(plan, 0)` 在规划前让调用方分配规划或`cufftGetSize` 所报告的所需工作领域。 `cufftSetWorkArea` 验证对齐和可用设备范围，并在不同步流的情况下绑定缓冲。 保持计划和通过图形执行所抓取的每一个缓冲进行变换。当替换 SDK - 拥有的抓痕时，该计划保留旧的配置，直到销毁已经捕捉到的内核保存住他们的地址。 FP16 / BF16 Xt 执行和多个 GPUs 仍然开放。

RTX 3080 检查，由CUDA 12.9头文件覆盖分配、 FP32 复杂和真实变换、 FP64 复杂变换、 图捕获期间重新绑定、 以及无效的工作区域编成。 3 × 5 rank-2 Xt 案件根据 CPU DFT 校验两个批次。 [工作领域回归](../tests/fft_xt_workarea.c) - [PlanMany 回归](../tests/fft_plan_many.c)

同一主环境上的两条主机线运行独立的 FP32 复合变换，与 CPU DFT 匹配 48 RTX 结果。 主机回归操作在六个逻辑背景下同时进行计划创建和处置。

`cufftMakePlanMany64` , `cufftGetSizeMany64` 和 `cufftGetSizeMany` 使用 rank-1 前进和 rank-2 和 rank-3 装入或嵌入的复杂规划路径。 工作区查询使调用方的计划保持不变。 几何超出执行签名范围 32-bit 在缩小范围前拒绝区域。 RTX 3080 测试将两个工作区查询进行比较，用一个保护值设置一个调用方拥有的工作区，并核实批次 FP32 C2C 两种布局的变换 CPU DFT . [规划和查询测试](../tests/cufft_plan_many64_gpu.c)

Rank-2 和 rank-3 复杂计划收集嵌入或间断输入到密闭的设备工作区，并在保存输出孔的同时将结果散落。 元素移动的输出批次需要脱节地址间隔。 RTX 3080 回归检查 FP32 和 FP64 , 现场和场外执行，并重放已修改的输入。 [嵌入式布局回归](../tests/cufft_embedded_complex_gpu.c)

包装 rank-3 C2C, R2C, C2R, Z2Z, D2Z 和 Z2D 支持 `cufftPlan3d`、 `cufftMakePlan3d`、 大小查询和 `cufftXtMakePlanMany`。 它们使用三个一维通道和设备侧轴的排列。 实际变换使用 `2 * (nz / 2 + 1)` 真实的每行卡路里，每行的缓冲区与 `nz / 2 + 1` 复杂文件箱相同。 使用默认的布局或匹配有单位步数的直线插嵌入。明确的加插布局还使用单独的输入和输出缓冲。 C2R 和 Z2D 在所有三个轴上使用 Hermitian 的对称法重建负频率一半。 `cufftEstimate1d`、 `cufftEstimate2d`、 `cufftEstimate3d` 和 `cufftEstimateMany` 报告 SDK 所支持的几何方法的工作区，但不初始化 GPU。 CPU 固定包括包装布局、 rank-1 大步、默认嵌入和溢出。[估计回归](../tests/cufft_estimate_cpu.c) RTX 3080 回归比较了包装转换为 CPU DFT 引用，检查呼叫员工作区保护，以及由专用和Xt APIs 创建到 CUDA Graph的重播计划。实际转换覆盖 2 × 3 × 4 和 2 × 3 × 5 几何。[FP32 rank-3 回归](../tests/cufft_plan3d_c2c_gpu.c) = [FP64 rank-3 回归](../tests/cufft_plan3d_z2z_gpu.c) □ [FP32 rank-3 真实回归](../tests/cufft_plan3d_real_gpu.c) □ [FP64 rank-3 真实回归](../tests/cufft_plan3d_real64_gpu.c) □ [添加 rank-3 真实回归](../tests/cufft_plan3d_padded_gpu.c) ° [cuFFT 12.9 API](https://docs.nvidia.com/cuda/archive/12.9.2/cufft/index.html#cufftplan3d)

<a id="cublaslt-exported-calls-and-gemm-limits"></a>
### cuBLASLt导出电话和GEMM限

16出口的函数为`cublasLtCreate`、`cublasLtDestroy`、`cublasLtMatrixLayoutCreate`、`cublasLtMatrixLayoutDestroy`、`cublasLtMatrixLayoutSetAttribute`、`cublasLtMatrixLayoutGetAttribute`、`cublasLtMatmulDescCreate`、`cublasLtMatmulDescDestroy`、`cublasLtMatmulDescSetAttribute`、`cublasLtMatmulDescGetAttribute`、`cublasLtMatmulPreferenceCreate`、`cublasLtMatmulPreferenceDestroy`、`cublasLtMatmulPreferenceSetAttribute`、`cublasLtMatmulPreferenceGetAttribute`、`cublasLtMatmulAlgoGetHeuristic`和`cublasLtMatmul`。这些功能涵盖物体生命周期和元数据、一个超常结果和一个GEMM执行；它们并不意味着cuBLASLt API的其余部分存在。

GEMM 路径接受 2D 行主体或列主体布局，布局具有领先尺寸和条块。 A和 B 必须具有相同的 FP32、 FP16 或 BF16 类型。 C和 D 必须共享输出类型，即输入类型或 FP32。 计算和比例为 FP32 ; Alpha 和 Beta 是主机天线。N/T/C 转换操作为真实数据支持，所有四个版式都需要在请求 C ( conjuction transport) 时使用相同的顺序。 A 或 B 可以从一个批次或零批次中播放，C 也可以使用零批次。 C 和 D 尺寸、 顺序和批次数必须匹配；省略的 C 描述符使用 D 的描述符。C和D的外端可能有不同的引力尺寸；位置为 C/D 的控件需要相同的描述处理。 输出批次不能重叠。 默认值、 偏差值、 ReLU、 GELU 及其偏差上下文使用主机alpha和beta，以及由超动选择的零工作区算法。 双端前导号接受 D 行的矢量、 可选批次的批量、 FP32、 FP16 或 BF16 偏差存储。RTX 3080测试涵盖FP32 GELU和混合储存 GELU_BIAS、行和列主要布局、批量广播、缩放和铺垫。 [硬件测试](../tests/cublaslt_matmul.c) 复杂算术、混合的 A/B 输入类型、指针- array/planar 批次、其他上下文、设备端标量指针、不支持的偏好模式和其他算法被拒绝或无法获得。

`include/` 中的头文件声明了与源兼容的子集；它们不代表完整的 NVIDIA SDK 头文件。 cuDNN 遗产和后端 C 声明使用了官方 cuDNN 9.28.1头文件的 ABI 值。 测试的操作图是编译为 cuDNN 执行计划的 cuDNN 描述符 DAG。 CUDA 图捕获和重放可以记录使用支持的无同步操作的库呼叫。NVIDIA cuDNN 前端 v1.33.0 C++ 客户通过超自然计划行使 FP32 Convolution+bias+ ReLU 和批量的 matmul+bias+ ReLU。 Mattmul 客户将所有 18 输出( 9 非零) 匹配为最大绝对错误 0, 并使用了 512 字节的工作区。 其他前端图形需要单独验证。

<a id="cuda-c-runtime-compilation"></a>
### CUDA C++ 运行时汇编

SDK出口所有 26 NVRTC C 符号，根据 NVIDIA NVRTC 12.9.86. 进行审计，它们涵盖程序生命周期、 version/error 文本、 支持结构查询、 汇编、 PTX、 CUBIN、 LTO IR、 日志、 C++ 名称表达式、 OptiX IR、 PCH 和汇编回调。 与 NVIDIA 头文件一起创建的本地 C 客户端编译了独立程序，与一个模拟模板头和汇编时间定义平行。生成的 PTX, 直接的 CUBIN 和重新编译的 PTX , 在 RTX 3080. 上生成了所有 259 预期的整数。 无效的 CUDA C++ 和一个未知的选项返回了 NVIDIA 错误代码( 6 和 5) 和诊断。 未修改的 Numba 0.59.1 还编译了 CUDA C++ , 通常包括路径和可移动的代号选项。直线流上的处决与 257 FP32 值和两个保护词匹配。

NVIDIA 释放一些带有弱 ELF 绑定功能的即时内核条目。在连接设备后，SDK 在其最后 sm_86 镜像的私人副本中向 NVK 进口商披露一个定义的、默认可见的弱CUDA 项。输入镜像、 设备代码和设备链接分辨率保留其原始内容或行为。

<a id="linux-elf-compiler-workers"></a>
### Linux ELF 编译员

装载器根据定义的 ELF 镜像解决了 TLS 导入。 CPU 检查通过两个线程核查独立的存储，然后在发布模块 ID 之前拒绝尚未解决的 TLS 导入。 Linux pthread 属性检查验证内存保护区和线索外损耗器。

与世隔绝 NVIDIA NVRTC , nvJitLink 和 libNVVM 工人通过编译、链接和 GPU 执行检查 RTX 3080. 未修改 Numba 0.59.1 也通过 CUDA C++ 编译通过 NVRTC 以及混合型和异构内核 NVIDIA libNVVM 。 cuDNN 9.28.1 ELF 通过了 LRN 说明性生命周期 CPU 原页 CUDA Runtime 设备查点和原始 cuDNN GPU 执行无结果。

<a id="stream-host-functions"></a>
### 流式主机函数

Driver 和 Runtime 的主机函数等待前序 GPU 工作完成，再由主机线程执行回调。
同一 Vulkan 队列的后续工作等待回调完成。RTX 3080 测试验证了回调前的锁页内存回读、
回调阻塞期间事件仍未完成，以及回调后的 GPU 运算结果。测试也覆盖按版本查询
每线程默认流入口和流的销毁。IPC 事件导入和导出返回 `NOT_SUPPORTED`。

在回调尚未返回时，使用空流或 `CU_STREAM_LEGACY` 提交 kernel 后即可返回。
完成事件在回调放行后才结束，两个测试均核对了 17 个向量结果和输出保护区。

[硬件测试](../tests/cuda_host_function.c) · [CUDA 同步行为](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-driver-api/api-sync-behavior.html)

### CUDA Graph 主机节点

Driver 和 Runtime Graph 支持显式添加主机节点，也可捕获 `cudaLaunchHostFunc`。
重放时，回调按图依赖提交到上下文的主机函数队列，完成状态记录在启动流上。
源图、克隆图和执行实例各自保留
回调参数，已经提交的回调继续使用提交时的函数与参数。

RTX 3080 测试确认捕获阶段回调不会提前运行，重放时回调能读到前序 GPU 写入锁页
内存的数据，后续 GPU 拷贝也能读到回调写入的值。每次重放执行一次回调，测试同时
覆盖 Driver 和 Runtime 的节点参数与快照行为。
[GPU 回归](../tests/cuda_graph_host_nodes_gpu.c) ·
[CUDA 12.9 Graph API](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-runtime-api/group__CUDART__GRAPH.html)

<a id="host-thread-device-discovery"></a>
### 主机线索设备发现

一个进程可以从任何主机线索中初始化 CUDA。 Driver 发布物理设备元数据而不考虑其逻辑 Vulkan 上下文的寿命。 Driver 和 Runtime 设备查点、 结构、 UUID、 PCI 身份和分配限制不会将上下文与调用线索捆绑在一起。 一个未连接的线从 `cuCtxGetCurrent` 接收空控。

在 RTX 3080, 上，一名工人初始化了 CUDA 并退出。 主线随后分配了设备内存并验证了 GPU 写入。 另外四条线索继续读取同一设备属性，主线三次重设并重新创建主上下文，并在每次重置后验证了 GPU 回溯。 [硬件测试](../tests/cuda_device_discovery_threads.c) ° [NVIDIA 上下文 API](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-driver-api/group__CUDA__CTX.html)

<a id="shared-primary-context-and-per-thread-capture"></a>
### 共享主上下文和每条抓取

主机线索可以绑定设备主上下文，交换 CUDA 流和其中的事件，并发布 GPU 操作。 清晰的上下文、 流和事件同步快照提交了工作，并在栅栏等候期间释放 Driver 哑巴。 现有的同步副本和资源回收使用所订购的 Vulkan 队列。

RTX 3080 验证了一个交叉线索事件，而另一个线程创建并摧毁了一个事件。 两个同时出现的每个线索默认串存生成了不同的图表并重播了 128 预想的字节。 一个线程本地抓取只能通过启动线结束，而一个清晰线索上的松动抓取则被转到另一个线程。

[硬件测试](../tests/cuda_host_function.c) · [捕获测试](../tests/cuda_multihost_graph.c) · [NVIDIA河 API](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-driver-api/group__CUDA__STREAM.html)

<a id="companion-libraries-on-multiple-host-threads"></a>
### 多个主机线索上的合作库

cuDNN、cuFFT、cuSOLVER、cuSPARSE、cuBLAS和cuBLASLt支持对共享主上下文的线程进行单独的控点或计划。 cuDNN-人口众多的CUDA图通过另一个主机线上的Driver图形克隆保持其保留的执行计划，包括在释放计划的客户端后。两个cuSPARSE主机线运行着14 CSR和CSC SpMV 病例，并进行了CPU参考查询。两名 cuBLASLt 工人完成了 CUDA GEMM 和描述回归。 经典 cuBLAS 也接受一个共享控点，当控点 CUDA 上下文在每条线上时，RTX 3080 测试使用一个共同的清晰流，并匹配两个主机线上的8个有保护的 SGEMM 值。 共享控点的应用程序会协调其流、 工作区和数学模式的更改。

[cuDNN 图形回归](../tests/cudnn_graph_cuda.c) · [cuSPARSE SpMV 回归](../tests/cusparse_spmv.c) · [共享 cuBLAS 回归](../tests/library_streams.c) · [NVIDIA cuBLAS 线程安全](https://docs.nvidia.com/cuda/archive/12.9.2/cublas/index.html#thread-safety)

<a id="runtime-primary-context-selection"></a>
### Runtime 主要上下文选择

`cudaInitDevice` 初始化设备主上下文并保存调用线索当前上下文。当 `cudaInitDeviceFlagsAreValid` 已经设置。 `cudaSetDevice` 将主要环境与 `cuCtxSetCurrent` ,包括明确 Driver 上下文为当前。 Runtime 业务继续使用相同的互换规则下的现有明确上下文。

[Runtime 国旗和 GPU 回溯测试](../tests/device_flags.c) · [NVIDIA Driver和Runtime插座](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-runtime-api/group__CUDART__DRIVER.html)

<a id="device-reset-and-context-lifetimes"></a>
### 设备重设和上下文寿命

Driver 输出 `cuDevicePrimaryCtxReset` 和 `cuDevicePrimaryCtxReset_v2` , 包括版本化的入口查询。 一次主要重置等待队列设备的工作，并退出旧的主上下文 ID 及其资源。 保留引用仍然可以释放，而明确的 Driver 上下文保存着资源。

当调用器匹配并保存其它线程上的不透明上下文处理时，破坏一个明确的上下文会弹出当前条目。 使用破坏当前上下文的报告 Driver 或 Runtime 错误的操作 709. 一个对等点可以弹出控点并恢复 GPU 的工作。硬件测试使用 NVIDIA ' s CUDA 12.9 头文件在恢复之前和之后检查公开错误路径和内存回溯。 [上下文寿命测试](../tests/cuda_device_discovery_threads.c) - [NVIDIA 上下文 API](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-driver-api/group__CUDA__CTX.html)

`cudaDeviceReset` 及其失效的别名 `cudaThreadExit` 在下一个需要设备上下文的操作中重新启用 Runtime。 主要上下文的常规配置、 锁定的主机资源、 流、 事件、 图和装入模块被回收。 从默认或清晰的内存集合中发出的活流排序分配在 Runtime 重设中，需要明确的自由。当一个明确的 Driver 上下文为时，Runtime 重新卸载其 Runtime - 装入的内核模块，并清除 Runtime 启动状态。 上下文及其 Driver 对象保持实时。 注册的 Fatbin 元数据在重新启用后生存并提供内核镜像。

在RTX 3080,客户中，NVIDIA CUDA 12.9头文件对Driver重置 ABIs、推迟原始保留释放、普通分配清理以及通过Runtime重置的默认和定制集合分配的存续进行了验证。 注册内核测试在重置和检查259 GPU结果和输出保护后重新装入了同一个fatbin桶项。原NVIDIA型和XLU样本完成了Runtime重置调用。

[重设测试](../tests/device_reset.c) · [NVIDIA Runtime 重设](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-runtime-api/group__CUDART__DEVICE.html#cudaDeviceReset) · [NVIDIA 主上下文重置](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-driver-api/group__CUDA__PRIMARY__CTX.html#cuDevicePrimaryCtxReset)

<a id="context-local-storage-and-profiler-control"></a>
### 本地存储和配置控制

Driver 将 CUDART 上下文本地存储 v0301 表通过 `cuGetExportTable` 曝光。 存储范围被覆盖到上下文中。 RTX 3080 测试在回调返回和主上下文重置销毁期间进行了检查。 其他私人出口表格需要个人支持。 [主机测试](../tests/context_local_storage_cpu.c)

`cuProfilerStart`、`cuProfilerStop`、`cudaProfilerStart`和`cudaProfilerStop`暴露了剖析器控制 ABI。在 RTX 3080 中，测试核实了 Driver 上下文验证，通过两个接口进行了搜索和重复调用，没有附加剖析档器。 [配置测试](../tests/cuda_profiler_control.c)

<a id="cupti-launch-activities"></a>
### CUPTI启动活动

`libcupti_nvk.dylib` 显示 CUPTI 12.9 活动子集有调用器自有的缓冲、记录迭代、冲洗和整个流程的投放记录。 Driver 和 Runtime 内核启动记录带有相关身份。 上下同时的内核追踪显示Kernel9 记录，其中的ID和Vulkan 设备时标都绘制在主机单声钟上。 队列、 提交和完成时间被报告为未知。

注册回调，启用 Driver 和 Runtime 活动类型，并启用一个活的同步内核 CUDA 通过 `cuptiActivityEnableContext` . 在停止活动之前使已启动的工作同步化并冲刷。全球同时启动核心和额外活动类型需要得到进一步支持。 RTX 3080 常规固定检查 Runtime 启动，每行默认流 Runtime 启动和直接启动 Driver 通过《公约》 PTDS 入口。 它验证相关性，匹配 CUDA 结果和防护，零下降记录，以及停止在禁用后收集。 调回订阅、度量和剖析器整合在此启动子集之外需要单独的资格认证。 [RTX 回归](../tests/cupti_runtime_driver_join_gpu.c) · [CUPTI 12.9活动 API](https://docs.nvidia.com/cupti/12.9/api/group__CUPTI__ACTIVITY__API.html)

<a id="cuda-stream-identity"></a>
### CUDA 流身份

`cuStreamGetId`、 `cudaStreamGetId`、 `cuStreamGetDevice` 和 `cudaStreamGetDevice` 识别流及其设备。 Driver 和 Runtime 共享 IDs。 清晰的流将他们的ID保存在生命中。 遗留的流每个上下文都有ID, 而每个主机都有一个 ID- thread/context 配对。RTX 3080 测试涵盖默认流编译模式、 上下文 push/pop、 流娱乐、 设备零以及 CUDA 12.0 和 12.8 解析器边界。 [流体测试](../tests/stream_metadata_identity_gpu.c)

<a id="cuda-graph-capture-and-replay"></a>
### CUDA 图捕获和重播

Driver 和 Runtime 串流捕捉 APIs 能够添加或替换捕获流的未解决依赖关系。 替换可以清除边框。 从源流依赖关系组中明确删除的分支可以在捕获结束时保持分离。 稍后排队的分支仍需要加入捕捉。版本的 APIs 通过抓取和查询包含支持的边缘注释，包括抓取的事件依赖性。 可执行的图形需要普通的全序列边。 程序依赖性不计为分支连接。 RTX 3080 固定值重播了由此产生的 DAG 并检查未合并的分支与新工作的拒绝情况。 [流捕获回归](../tests/cuda_graph.c) - [CUDA 12.9 Driver 流](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-driver-api/group__CUDA__STREAM.html)

Driver 和 Runtime 共享图形控点。 清晰或每条路径流可以捕捉 CUBINE 内核、 打字设备填充、 设备复制件和从 SDK - 分配的固定主机缓冲区的无同步副本。 捕获的标准事件包含叉子和连接的依存性。 图表检查报告节点类型、 依存性、 边缘说明和无流入边缘的结点。Driver 和 Runtime 根查询反映依赖性删除和恢复，支持只进行点数和捆绑的数组查询。 [根和填充回归](../tests/cuda_graph_memset_nodes.c)

抓取可使用 Driver 或 Runtime `StreamBeginCaptureToGraph` 将内核和填充到已有的图表中。 所提供的依赖度用作初始抓取边界。 RTX 3080 回归检查重复抓取、 返回的图形控点，以及销毁源图后执行。 [抓图回归](../tests/stream_capture_to_graph_rtx.c)

Driver `cuGraphAddKernelNode` 和 `_v2` 和 Runtime `cudaGraphAddKernelNode` 接受 `kernelParams` 数组或装入 `extra` 缓冲。 Driver 和 Runtime 可执行设置也接受两种格式。 节点创建和更新使用 Cubin 参数元数据复制参数字节。 直接 `cuLaunchKernel` 可以从包装缓冲中启动或捕获。RTX 3080测试检查缓冲范围、链 Driver 和 Runtime 库内核，并在更改调用方的参数存储后核实保密结果。 [内核节回归](../tests/cuda_graph_exec_kernel_params.c)

Driver `cuGraphKernelNodeGetParams` 和 `cuGraphKernelNodeSetParams` 支持原始和 v2 ABIs。 Getter 以最近提供的格式返回节点所有参数。 设置器复制参数并更新源图。 经证实的可执行文件保留其快照。 在活动流捕捉过程中的更新仍然打开。 [Driver 源节回归](../tests/cuda_graph_kernel_node_params_gpu.c)

Runtime `cudaGraphKernelNodeGetParams` 和 `cudaGraphKernelNodeSetParams` 保存已注册的主机功能和 `cudaKernel_t` 标语，以及指针组和包装参数。 Runtime - 创建或捕获的节点通过克隆和源编辑保留其功能标语。 RTX 3080 测试使用已注册的主机根和库内核，然后在克隆、修改、捕捉和重播后检查 CPU - 预期值。使用节点时保持原Runtime登记或库的活性。 [Runtime 源节回归](../tests/cuda_graph_kernel_node_params_runtime_gpu.cpp)

Kernel 节点查询报告支持的集、 合作启动和优先属性。 Driver 和 Runtime 克隆了支持的图形表层，并用其直接源图解析结点。 RTX 3080 检查覆盖不同的控点、 复制依赖性和内核参数、 多代映射，并在销毁源后重播。 带有分配或自由节点的图表被克隆人拒绝。 [图形克隆回归](../tests/cuda_graph_clone.c)

Driver 和 Runtime 子节点嵌入其输入图的深处副本。 验证快照将嵌入节点和依赖性，而执行文件保留了在源图销毁后重播所需的工作。 RTX 3080 回归将两个独立的矢量进行跨子边界的添加，并检查嵌入的克隆映射和所有权。 嵌入的图形不包括分配和自由节点。 [子图回归](../tests/cuda_graph_child.c)

图节点删除后，事件边缘将被删除，并保留在编辑前的即时执行。 节点删除可以在图表中找到，没有分配或空节点。 可执行的子参数替换会接受相同的节点顺序、 类型和边缘。 它会保留以前的快照，直到执行文件被销毁。RTX 3080 回归校验了两个围绕替换键排队的启动。 即使当源图被编辑和销毁时 , 也会出现不同的字节。 以子节点的全可执行更新仍然打开。 [图形突变回归](../tests/cuda_graph_mutation.c) / [CUDA 12.9 Runtime 图APIs](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-runtime-api/group__CUDART__GRAPH.html)

通用 Driver 和 Runtime 节点设置器可以在克隆所有权下替换源子子图。 先前的即时执行器保留了它们的快照。 RTX 3080 测试检查了重新恢复之前和之后的嵌套启动输出以及保留参数字节的处理。 [源子节点更新测试](../tests/cuda_graph_node_set_params.c)

版本的 Driver 内核参数设置器和 Runtime 设置器更新了未来可执行图的发布。 它们接受同一 CUDA 上下文中的不同的内核，并根据其 CUBIN 签名复制参数。 RTX 3080 测试由官方头文件组成，覆盖以不同参数数和大小、 交叉文本拒绝、 已经排队的启动、 调用器参数变化和源图独立替换函数。参数阵列使用 `kernelParams`。 动态平行性仍然打开。 [可执行内核参数测试](../tests/cuda_graph_exec_kernel_params.c)

Driver 和 Runtime 图APIs 创建并查询 8-bit, 16-bit, 和 32-bit 间距节点，并更新其源值或可执行参数。 编辑适用于随后的启动并保存已排队执行的快照。 可执行文件可以在相同的分配类型中切换目的地。 单维节点可以改变宽度和元素大小。 两维更新可以保留宽度、 高度、 投放和元素大小。RTX 3080 固定检查键入填充、行垫、目的地更改和参数拒绝。 [图形映射回归](../tests/cuda_graph_memset_nodes.c)

Driver 和 Runtime 也暴露了清晰的记录，等待节点并通过捕获流上的外部事件标记捕捉它们。 记录节点可以刷新每次重播的时间戳。 等待节点使用共享设备队列上的最新记录提交文件，包括该设备上其他 CUDA 上下文的事件。图节点和可执行节点设置程序更新了它们自己用于未来启动的快照。 保持节点引用的事件在使用它们时保持生命状态。 RTX 3080 回归删除了一个较早的源节点，然后更新剩余记录或等待可执行的节点。 它核查源节点保留了它的事件，排队的跨流依赖性在原始事件的删除中得以幸存。 [可执行事件设置回归](../tests/cuda_graph_exec_event_setters.c)

Driver 和 Runtime 图形执行程序支持启用或禁用内核、 memset 和 memcpy 节点。 禁用节点会被跳过，而其依赖性仍留在执行命令中；每个可执行文件都保留独立的标记，即时启动，兼容的完整更新则保存当前标记。 此子组接受用于即时化的图表中的节点控点，并拒绝删除的节点和不支持的节点类型。 焦点固定也检查克隆启动的和启用的。 Driver 和 Runtime 声明符合其公开 ABI . [可执行节点启用回归](../tests/cuda_graph_node_enabled.c) · [CUDA 12.9 Runtime 图APIs](https://docs.nvidia.com/cuda/archive/12.9.2/cuda-runtime-api/group__CUDART__GRAPH.html) 集中的固定点传递 RTX 3080.

CUDA 11.3 Driver 和 Runtime 用户目标 APIs 支持共享引用，将所有权转换为图形和不同步销毁。 图形克隆、 可执行快照和队列启动保留了它们使用的引用。 RTX 3080 测试在销毁源代码和克隆后重放一个捕获的填充，校验输出，在销毁可执行文件后观察到一个完全的破坏信号。 [图形用户对象主机测试](../tests/cuda_graph_user_object_host.c) ° [CUDA 11.3 ABI试验](../tests/cuda_user_object_abi.c)

使用标记 0 的验证保留了与图形控点无关的抓取内核参数。 重放验证复制和填充范围及内核控点，然后将图表按表情顺序提交到共享的 GPU 队列中。 兼容更新取代了用于未来启动的快照。 失败更新保存了可执行文件。 保留内核及其模块在执行过程中使用的设备缓冲。

开 RTX 3080, 与官方对立的客户 CUDA 12.9 头领抓住一个七节 DAG 两条流有7个边缘。 抓取目标时未触及。 测试了两个重放 258 整数结果和保护词，包括修改被钉住的输入数据并用数值参数捕捉。 额外的检查覆盖了无效性、 未加入的流、 自由的复制目的地、 可执行更新和 perthread Driver 查找 ABI 。图形事件测试计时了两次重播、核实结果和在制片流和消费图上保护，并检查了独立的图形和可执行事件更新。在提交任何节点之前，被摧毁的事件被否决。替换事件恢复了可执行文件。 A Driver 测试在主上下文的待决事件的明确背景中等待。 cuBLAS FP32 GEMM 续续 cuDNN ReLU 重播产生了所有四个预期结果并保存了两个保护区 [图表测试](../tests/cuda_graph.c) · [跨库测试](../tests/library_streams.c) · [NVIDIA图 APIs](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-runtime-api/group__CUDART__GRAPH.html)

Driver 和 Runtime DOT 出口商为所捕捉的图形撰写节点 IDs, 依赖关系、 内核名称和传输方向。 动画输出包括启动尺寸、 内存操作大小、 流事件和节点控点以及边缘注释。RTX 3080 回归，由正式 CUDA 12.9 头文件在所捕捉的复制件、填充和内核图上验证出口情况，包括验证和操作系统错误，然后成功重放同一图。 [DOT 回归](../tests/graph_dot.c)

抓取路径覆盖每个图形的一个主机线索和一个上下文。 抓取的主机缓冲必须是 SDK - 分配和固定的。 可选传输、 设备侧图启动、 交叉设备事件等待、 外部网状和用于其他节点类型的设置仍然打开。 [图形内存节点](#cuda-graph-memory-nodes) 有单独的覆盖。

<a id="cudnn-backend-reduction-storage"></a>
### cuDNN 后端减少储存

ADD、MUL、MIN和MAX的削减接受FP16、BF16和FP32的独立的输入进步。它们积累并在FP32中存储。FP32的结果可以直接捆绑起来或储存在工作区进行下游操作。RTX 3080前端 v1.33.0的固定检查直接检查ADD的结果、虚拟MAX的结果以及MIN和MUL的两种输出表。它用两个 16-bit 格式的修改输入校验粘贴和 CUDA Graph重放。 后端描述符在定稿时拒绝不支持的运算符，可以在被拒绝的运算符之后校正和定稿。 [前端减少回归](../tests/cudnn_frontend.cpp) - [cuDNN 图形支持面](https://docs.nvidia.com/deeplearning/cudnn/latest/developer/graph-api.html)

<a id="cudnn-convolution-captured-into-cuda-graph"></a>
### cuDNN 变异成 CUDA Graph

已包装的 FP32 NCHW / OIHW 启动使用 104-byte v2 参数块。 FP16、 BF16 和标注的 FP32 启动使用 152-byte v3 块块，有独立的源、过滤器和目的地长。 捕获的每个节点按值保留其参数。 通过重播保持 cuDNN 控点和设备配置。

开 RTX 3080, 横跨两个流的图形 1 × 1 变换到 y = 3x. 每次重播都运行错误计算，输入梯度变换和重量更新 GPU 。主机检查了更新前的错误和输入梯度，以及相对于 FP32 参考材料：在 25 更新，在 26th 重放，完全重放 3. 捕获记录了一个设备复制件和三个内核节点，并让目标未动，直到重放。 此结果覆盖了四个样的训练案例。 [遗产训练测试](../tests/cudnn_backward.c)

cuDNN 后端测试还捕获并重新播放了变速+bias+ ReLU 和一个清晰的引擎，每个计划都有 90 参考输出。后向数据和后向过滤器计划生成了 32 和 54 参考输出。每个重播都匹配 CPU 引用和测试检查输出保护。 [后端抓取测试](../tests/cudnn_graph.c) 和 [CUDA 流捕捉](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html#creating-a-graph-using-stream-capture)

Rank-4 和 rank-5 革命支持匹配 FP32, FP16 或 BF16 在所有带有 FP32 计算和主机 FP32 alpha 和 beta 的张量上存储。 前方使用 IMPLICIT_GEMM。 后向数据和后向过滤器使用 ALGO_1。 过滤器被包装 OIHW / OHWI 或 OIDHW / ODHWI。 数据张量支持积极的不重叠元素步。 两种支持组、 步态、 放大、 交叉坐标和变速。遗留电话需要匹配存储。 后端计划还允许有 FP16 或 BF16 源和 FP32 目标的对子用于前方、 输入梯度和过滤梯度操作。

6个 RTX 3080 案例覆盖了所有三种存储类型，并投放频道第一和频道最后数据、1个遗留的前向输出和梯度传球以及2个后端计划重播每个案例。它们对照双精度 CPU 散射引用检查了 5,688 值。 FP16 和 BF16 匹配了参考存储比特。测试还检查了NAN目的地的零beta、非零beta、保护区和拒绝误差或尺寸过低的装配物，然后写作。 NVIDIA cuDNN 前端 v1.33.0 建造并实施了 FP16 和 BF16 NHWC 向前推进、输入梯度和过滤梯度，在一个计划中核查72 进一步值。 [后端和遗留测试](../tests/cudnn_graph.c) · [前端测试](../tests/cudnn_frontend.cpp) · [NVIDIA 变换配置](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.12.0/api/cudnn-cnn-library.html#cudnnconvolutionforward)

Nd 设置和获取器的变换和过滤支持两个或三个空间轴。 遗留的 Nd 查询计算了相应的 rank-4 或 rank-5 输出形状，过滤器大小查询使用实际存储宽度。 三维内核使用 200-byte 参数块，输入、 过滤和输出则使用不同的长步。

六个 3D RTX 3080 核实的案件 17,136 前向输出和梯度值，并检查了粘贴边界保护。 它们覆盖 FP32 , FP16 和 BF16 ,投进 NCDHW 和 NDHWC 数据，打包 OIDHW 和 ODHWI 过滤器，组合和放大，零和非零beta，以及 2 CUDA 使用已修改的输入重放图。 NVIDIA cuDNN 9.28.1 头文件开的是同一个套房两个 NVIDIA cuDNN 前端 v1.33.0 图表已校验 144 或 FP16 和 BF16 输出和梯度，使用推理的前形、不对称的深度斜体，以及 NDHWC 数据。 [遗产和后端测试](../tests/cudnn_graph.c) · [前端测试](../tests/cudnn_frontend.cpp) · [NVIDIA Nd 革命 API](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.12.0/api/cudnn-cnn-library.html#cudnnsetconvolutionnddescriptor)

<a id="folded-convolution-and-2d-fft-backward-data"></a>
### 折叠变现和 2D FFT 后向数据

\ `cudnnGetFoldedConvBackwardDataDescriptors\` 为 FP32、 四级、 二维互相关和单位放大而建构折叠和变形。 RTX 3080 回归后，通过过滤折叠、 dY 折叠、 后向变形和梯度演化，跟随返回的描述符。

遗留的 FP32 \ `FFT_TILING\` 路径使用 cuFFT R2C 和 C2R 变换，以在句柄流上提供的工作区中积累 2D 瓷砖。 RTX 3080 检查将 17,226 梯度与 NCHW 和 NHWC 的直接变异进行比较，包括组合式变速、 步态、 放大、 过滤器逆转、 alpha/beta 和填充区保护。 最大绝对错误是 1.79e-7. 此路径返回 CUDA 图捕获中的\ `CUDNN_STATUS_NOT_SUPPORTED\`。[FFT 硬件测试](../tests/cudnn_conv2d_backward_fft_gpu.c) 和 [折叠硬件测试](../tests/probes/cudnn_folded_conv_backward_data_probe.c)

<a id="legacy-convolution-algorithm-queries-timed-search-and-bias-gradient"></a>
### 遗留的演算法查询、时间搜索和偏差梯度

遗留的算法最大数和 v7 查询显示每个方向有一个可运行的算法。 向前选择 IMPLICIT_GEMM。 两种梯度都选择 ALGO_1。 它们使用零工作区、 确定性输出和 FMA 数学。 记录时间为零，因为查询没有基准。 描述符存储了所有四种公开数学偏好，结果报告了 FMA 模式的实施。v7查询写下一个记录，即使调用器提供更大的数组。

3 Find 和 3 FindEx 调用 CUDA 流中可用的候选人基准。 查找设备上的临时 shows。 FindEx 使用调用者的缓冲并覆盖目标。 两者都运行一次热量并报告以 GPU 事件衡量的三次处决的平均毫秒。 它们等待停止事件后返回，拒绝对控件流进行主动捕捉。无工作区被视为零容量。 每一个方向目前都有一个确定性的零工作区 FMA 候选人。 [NVIDIA cuDNN 变迁搜索 API](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.21.1/api/cudnn-cnn-library.html#cudnnfindconvolutionforwardalgorithmex)

一个根据官方 cuDNN 9.28.1 头文件编辑的客户检查了 48-byte 算法结果 ABI, 询问了12 等级、储存类型和布局组合的所有三个方向，并在 RTX 3080. 上执行了返回的算法，它检查了无效的查询能力和形状、 首选往返旅行、 未写第二记录和数字结果。同一客户端对 12 配置的所有六个查找和 FindEx 入口进行计时。 它将 7,608 FindEx 输出与独立的 CPU 引用和检查保护区、 结果能力、 串流完成、 无效的间隔、 重叠和抓取拒绝进行对比。 测试了默认流和清晰的无阻断流。 [革命倒退](../tests/cudnn_graph.c)

`cudnnConvolutionBackwardBias`通过FP32累积和主机 FP32 缩放的分批和空间位置减少每个频道。输入梯度和偏差梯度使用匹配的 FP32、 FP16 或 BF16 储存。 Rank-4 和 rank-5 数据可能使用不重叠的正步。输出形状有单吨的分批和空间尺寸。6次 RTX 3080 测试检查了 54 偏差梯度值、 投影和卫士，每频道输入 195 或 525。 测试覆盖了 0 beta , 现有 NaN, 非零beta , 事件排序，CUDA Graph , 输入被修改，之前的拒绝写着坏形状、 缩放和重叠。 [遗留物ABI和硬件测试](../tests/cudnn_graph.c) · [NVIDIA 遗产演变](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.12.0/api/cudnn-cnn-library.html)

### cuDNN 融合卷积与偏置

显式选择 `IMPLICIT_PRECOMP_GEMM` 时使用现有 GPU 卷积内核，调用方工作区大小为零。
`cudnnConvolutionBiasActivationForward` 的 FP32 路径支持两种隐式卷积算法
搭配 ReLU，以及 `IMPLICIT_PRECOMP_GEMM` 搭配 IDENTITY。IDENTITY 保留卷积、
残差与偏置之和中的负值。

RTX 3080 回归将普通 PRECOMP 前向和各支持的融合组合与 CPU 参考值对比，
覆盖独立和原地残差，并验证 IDENTITY 搭配错误算法时输出保持原值。
[GPU 回归](../tests/cudnn_convolution_bias_activation.c) ·
[NVIDIA 融合卷积 API](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.28.1/api/cudnn-cnn-library.html#cudnnconvolutionbiasactivationforward)

<a id="cudnn-typed-legacy-activations"></a>
### cuDNN 键入的遗留启动

传统激活接口支持正步幅 rank-4 和 rank-5 张量的 FP32、FP16、BF16 sigmoid、tanh、ReLU、Clipped ReLU、ELU 和 Swish，使用 FP32 计算。RTX 3080 已验证 rank-4 的多布局前向和反向，以及 rank-5 NCDHW 的 18 个组合（六种模式 × 三种存储类型），并检查 alpha/beta、保护区和 CPU 参考值。[激活测试](../tests/cudnn_activation.c) · [rank-5 激活测试](../tests/cudnn_activation_rank5_gpu.c)

<a id="mixed-precision-convolution-graphs"></a>
### 混合精度变速图

后端点 ADD、SUB、MUL、DIV、EXP、LOG、ABS、NEG、IDENTITY、SQRT、RSQRT、RECIPROCAL、MIN、MAX和ReLU使用独立的FP32、FP16和BF16 温度存储法的FP32数学。内核只有在写出低精度张量时，才使用所宣布的宽度和长距和圆形来读。广播在扩展轴上使用零步。 虚拟 FP32 变速结果通过以下操作保持 FP32 , 直到图形指定一个狭窄的目的地。 图形使用不同的内核启动和工作区来进行虚拟反射。NVIDIA cuDNN 前端还核查了SUB、DIV、EXP、LOG、ABS、NEG、IDENTITY、SQRT、RSQRT、RECIPROCAL、MIN和MAX,并输入了FP16、BF16二进制广播存储和FP32产出。MIN/MAX以默认纳纳民族币模式忽略了一个纳民族民族，并按PTX的规定命令为负数和正数零。GEN_INDEX 沿所选轴写入 INT32 坐标。 整数比较接受播放 INT32 输入，并写入行标的 BOOL shor 包装八个元素，每个字节，最小值比特先写。 BINARY_SELECT 支持广播包装前置，匹配 FP32、 FP16 或 BF16 设备 1040 存储，和 FP32 主机 scalorends。 [NVIDIA cuDNN 后端图形文档](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.6.0/developer/graph-api.html)

RNG后端操作生成了rank-1至rank-5FP32张量的伯努利面罩。它接受INT64描述器种子值或INT32/INT64设备种子，并在每次启动时读取INT32/INT64设备抵消。 RTX 3080测试镜像验证了CPU Philox引用、投放输出卫士和CUDA图在更新设备偏移后进行重播。 [后端 RNG 测试](../tests/cudnn_graph.c) · [NVIDIA RNG说明性合同](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.28.0/api/cudnn-graph-library.html#cudnn-backend-operation-rng-descriptor)

在RTX 3080, NVIDIA cuDNN 前端v1.33.0 验证的216 FP32前向输出和梯度中，FP16或BF16前端输入在2D和3D.多图中捕捉了四张前端图，FP32偏差ADD,将MUL和ReLU作为四个CUDA图节点播放，每个图中使用的两幅重播改变了输入和偏差。全部 216 FP16 / BF16 输出值和目的投手匹配 CPU 引用。 在 37 比较中，变速中间体的过早四舍五入会改变最终值。 3D 图形也为 ReLU 提供了狭义的乘法结果。 [前端测试](../tests/cudnn_frontend.cpp) · [NVIDIA 图形数据类型](https://docs.nvidia.com/deeplearning/cudnn/v1.12.0/developer/graph-api.html)

<a id="device-linking-on-the-rtx-3080"></a>
### RTX 3080 上连接的设备

macOS nvJitLink 库导出 NVIDIA ' s CUDA 12.9 头文件使用的所有 14 调用目标，包括版本查询。其他 13 未翻译的拼写也可用于动态查询。本次审计涵盖 12.9 头文件 ABI。 旧小版本符号名称和额外输入格式需要单独测试。

NVIDIA 未经修改 `jitLto.cpp` 从 CUDA 样本 v12.9 汇编a SAXPY 内核及其设备功能分开 NVRTC 程序。 库将两者链接 LTO IR 模块进入 CUBIN 和 Driver 执行 RTX 3080. 两者 SDK 头文件和原件 NVIDIA 头文件构建了这个例子。 4,096 打印 FP32 结果与样本六位数输出精度的独立引用匹配。 4个同步链接控点还生成了不同的名称 PTX 内核不跨越其产出。 [NVIDIA CUDA样本 v12.9源](https://github.com/NVIDIA/cuda-samples/blob/cab7c66b4fcf35b09ea8fbc4c3c1a9272e92d997/Samples/4_CUDA_Libraries/jitLto/jitLto.cpp)

第二个客户端检查了 257 整数结果，input/output 卫兵检查了三个路径的一条清晰流。 它连接了内存和一个文件的两个 PTX 模块，连接了两个 NVRTC LTO IR 模块到 Cubin , 并要求连接这些 IR 模块中的 PTX 模块，然后再将其传递给另一个 nvJitLink 控点来生成 Cubin。 链接的 PTX 大小包括它终止 NUL。无效的选项和缺少的架构以允许日志检索和销毁的控点返回了供应商错误。 空日志报告为零字节，他们的抓取者写了一个 NUL。 [公共链接测试](../tests/nvjitlink_public.c)

<a id="cublas-vector-routines"></a>
### cuBLAS 矢量常规

FP32 SAXPY、SSCAL和SGEMV和FP64 DAXPY、DSCAL和DGEMV用主机或设备端标量在控管流上运行，RTX 3080测试比照CPU预期，对矢量值、转换模式和正负增量进行比较，FP32 Sdot/Snrm2/Sasum和FP64 Ddot/Dnrm2/Dasum支持主机和设备结果绑定。RTX 3080 测试涵盖矢量步进、多区块缩小和大小星系的稳定规范。 `cublasDgemm_v2` 和 `cublasDgemmStridedBatched` 支持真正的 FP64 矩阵，包括主机或设备端标量、 转换和清晰流。 RTX 3080 回归检查 CPU 参考、 领先分解布、 批量和缓冲保护使用官方 cuBLAS 头文件。 内核使用每输出一条线，并串联 K. [FP64 GEMM 测试](../tests/cublas_dgemm_double_gpu.c)。

`cublasCgemm_v2` 和 `cublasZgemm_v2` 及其支架的变体使用间断的 C32/C64 矩阵。 RTX 3080 测试涵盖转接和共鸣转接、主机和装置复合电路、负批次进步、带有有毒输出数据的 `beta=0` 和缓冲保护区。 [复杂 GEMM 测试](../tests/cublas_complex_gemm_gpu.c)

`cublasDotEx` 使用 FP32 和 FP64 当操作、结果和计算都使用相同的支持类型时，点减少。官方标题测试使用主机 FP32 结果和一个设备 FP64 后，将进行不支持的检查。 `cublasSgemmEx` 用途 FP32 计算和默认 GEMM 主机卡路里算法。 20 RTX 3080 情况包括四对转体， FP32 input/output , FP16 输入 FP32 或 FP16 输出，并且 BF16 输入 FP32 或 BF16 输出。 [GEMM 测试](../tests/gemm_ex.c) [FP32 矢量测试](../tests/cublas_vectors.c) · [FP64 矢量测试](../tests/cublas_vectors_double.c) · [FP32减试](../tests/cublas_reductions.c) · [FP64减试](../tests/cublas_reductions_double.c)

Complex C/Z `dotu` 和 `dotc` 使用 sm_86 平行减法。测试涵盖 `dotc` 中第一个矢量的相交、正负增量、主机和设备结果模式、空矢量和保护值。 [复杂的点测试](../tests/cublas_complex_dot_gpu.c)

复合 C/Z GEMV 支持主机或设备端标量和已签名矢量递增的N、T和同质转换操作。 RTX 3080 测试对照 CPU 引用进行两种精度检查，并包括零卡路里情况。 [复杂 GEMV 测试](../tests/cublas_complex_gemv_gpu.c)

分批的 GEMV 支持 FP32、 FP64、 C32 和 C64. RTX 3080 测试，覆盖列主 `N`、 `T` 和 `C` 操作、 签名的批量和矢量步进、 主机和装置卡路里，并订购一个非阻塞流。 每个批量在句柄流上排队 GEMV。 输出矢量必须是独立的。 [批次 GEMV 测试](../tests/cublas_gemv_strided_batched_gpu.c)

<a id="cusparse-coo"></a>
### cuSPARSE COO

COO 标注符含有以零或一基行和列指数的 32- 或 64-bit 储存。 SpMV 和 SpMM 使用带有转换支持和积累 GPU 上重复坐标的FP32 或 FP64 值。 SpMM 接受行或列总密度数据和条纹。 6 RTX 3080 检查覆盖精度、 转换模式、 重复和未排序坐标以及空 SpMV。 [硬件测试](../tests/cusparse_coo.c)

<a id="cusparse-sparse-triangular-solve"></a>
### cuSPARSE 分散的三角形解析

通用 SpSV 路径解析方形 FP32 和 FP64 CSR 系统，其填充、 单位或存储的对角值，并转换支持。 它验证分析描述符，并接受句柄流上的主机或设备 alpha。 RTX 3080 检查覆盖四个案例、 混合指数宽度和基数、 矩阵值更新和输出保护。当前的内核连续处理解答，并报告无外部工作区。 [硬件测试](../tests/cusparse_spsv.c)

Real FP32 / FP64 SpSM 解答方形 CSR 系统，有多个右侧和行或列高密度标注符。 Strided 列使用 GPU 复制件和调用者提供的在句柄流上的工作区。 RTX 3080 测试覆盖转换，包括索引基、主机端和设备端标量，以及当 B 和 C 共享相同布局时的就位操作。 [SpSM 回归](../tests/cusparse_spsm_gpu.c) · [NVIDIA cuSPARSE SpSM](https://docs.nvidia.com/cuda/archive/12.9.0/cusparse/index.html#cusparsespsm)

<a id="cusparse-sddmm-and-legacy-conversion"></a>
### cuSPARSE SDDMM和遗产转换

SDDMM 支持真实 FP32 / FP64 CSR 或 COO , 32- 或 64-bit 指数，包括索引基数、 行和列的密度输入、 转换和主机或设备端标量。 其缓冲大小查询返回零外部工作区。 RTX 3080 与官方建立测试 cuSPARSE 12.5.10.65 头文件比较 3 CSR / COO 案件数量 CPU 参考和练习缓冲保护值。 [SDDMM 测试](../tests/cusparse_sddmm_gpu.c)

遗留矩阵描述符披露其类型、 填充、 对角和索引基属性。 `cusparseXcoo2csr` 计算 CSR 行从分类的 32-bit COO 行指数中抵消，`cusparseCreateIdentityPermutation` 写零基身份指数。 测试使用明确的流，覆盖零和一个基数、 空行、 重复、 短缓冲和部分重叠的分配。 [遗留物 cuSPARSE 测试](../tests/cusparse_legacy_gpu.c)

COO 排序命令按行、 列、 或列分别签名 32-bit 坐标。 它保留等坐标的顺序，并可以选择重新排序调用按键旁的调用。 RTX 3080 测试使用官方 cuSPARSE 头文件，检查两个命令、 重复的键、 签名的坐标以及拒绝的错配和短缓冲。 调用者提供缓冲大小查询返回的工作区。 [COO类回归](../tests/cusparse_legacy_sort_gpu.c)

CSR 排序在每行内重新排序列索引，保存重复的顺序并可选择更新排列。 它共享 COO 排序设备模块。 RTX 3080 上的测试包含零和一基索引、 空行和错误匹配的工作区拒绝。 [CSR类回归](../tests/cusparse_legacy_csr_sort_gpu.c)

CSRGEAM2 使用分类的 32-bit 指数、 独立索引基数和 FP32、 FP64、 C32 或 C64 值，添加了常规 CSR 矩阵。 工作区查询大小为计数缓冲。 结构阶段构造 CSR 行偏移和可选的非零计数。 数字阶段合并列并评价 `alpha * A + beta * B`。请求在主机内存中进行计数，在返回控件流之前完成结构阶段。 [CSRGEAM2 回归](../tests/cusparse_csrgeam2_gpu.c)

传统 S/D/C/Z BSRMM 和 BSRMV 接受宽度大于 1 的普通区块，包括行主区块或列主区块以及零基指数或单基指数。 BSRMM 使用列主密度操作符。 S/D 矩阵路径将 BSR 扩展至临时 CSR , 并在句柄流上运行 SpMM。 C/Z 矩阵乘法接受了非转换的稀有操作符和不转换或移植的稠密操作符。BSRMV 接受所有四种类型的非传输的稀有操作。 这些直径不使用临时设备存储。 RTX 3080 测试与官方头文件一起制作，覆盖主机和设备天花板、输出板、 NAN 目的地为零beta和图回放。 [BSR 回归](../tests/cusparse_bsrmm_gpu.c)

<a id="cusparse-bsr-triangular-solve"></a>
### cuSPARSE BSR 三角式解析

遗留的 S/D/C/Z BSRsv2 路径因子是全对角块，带有部分对角。 它使用调用器提供的设备工作区来进行分析和解析。 RTX 3080 测试覆盖了非传输的清晰流、 零和一基索引、 主机和装置指针模式、 需要行转换的密集对角块、 单位对角块、 结构和数值为零的对角块。复杂的测试镜像还对照参考解决方案核对同族体转换，并核实一个复杂的数字零轴。

[真正的硬件测试](../tests/cusparse_bsrsv2_gpu.c) · [复杂的硬件测试](../tests/cusparse_bsrsv2_complex_gpu.c) · [CPU 参考](../tests/cusparse_bsrsv2_oracle_test.c)

<a id="cusparse-bsr-solve-with-multiple-right-hand-sides"></a>
### cuSPARSE BSR 多个右侧解答

遗留的 S/D/C/Z BSRSM2 导出查询空间，分析 BSR 三角矩阵，解决多个密度极右侧的问题，并报告零点。 稀疏的操作没有被传输。 密的右侧和解决方案接受 `transX` 所选择的两种布局。 分析和解决使用控点的流和一个调用器提供的 128-byte-aligned 工作区。

RTX 3080 测试用例包括四个精度、下三角形和上三角形、零和一基指数、主机和装置alpha以及带有行交换的全对角块。 它验证了两种密度布局的斜体、不同的引线尺寸、元素对齐输入和输出地址以及基于一个结构和数字的零对角报告。

[RTX 3080测试镜像](../tests/cusparse_bsrsm2_gpu.c) · [ABI检查](../tests/cusparse_bsrsm2_official_abi.c) · [CPU 参考](../tests/cusparse_bsrsm2_oracle.py)

<a id="cusparse-csr-spgemm"></a>
### cuSPARSE CSR SpGEMM

分阶段描述、工作估计、计算和复制 APIs 支持未转换、未划线 FP32 或 FP64 CSR ,具有独立性 32-/64-bit 索引数组和零/ 一基索引。 通过空工作区查询其大小，以及执行每个阶段的设备缓冲。 RTX 3080 与 NVIDIA 12.5.10.65 头文件和检查 FP32 主机缩放，首字母为 C , FP64 设备端标量，与 C 相同的宽度模式、 分类输出、 产品计数，以及清晰流中的短输出拒绝。 当前 default/deterministic 内核将稀疏的工作连成一系列。 它限制输出轴到 4,096 和中间产品 16,777,216. 内存估计和再利用算法是开放的。 [硬件测试](../tests/cusparse_spgemm.c) · [NVIDIA SpGEMM API](https://docs.nvidia.com/cuda/archive/12.9.2/cusparse/index.html#cusparsespgemm)

<a id="cusolver-dense-cholesky-hardware-validation"></a>
### cuSOLVER 密密库尔斯基硬件验证

输入 `cusolverDn{S,D}potrf_bufferSize`、 `potrf` 和 `potrs` 电话及其 `cusolverDnX` 和折旧的通用等同器使用为 `sm_86` 汇编的相同的四个 CUDA 内核。 倍增 A 选定的三角形，并解决右侧每侧的溢出物 B。 工作区查询返回零。执行启动在句柄流上，在设备上写入 `devInfo` , 并保持其他三角形和弯曲垫的完整。 正数 `devInfo` 给出第一个非正数轴，使用一个基于单一的索引。 错误的尺寸返回 `CUSOLVER_STATUS_INVALID_VALUE` , 当提供独立、 有效的设备信息缓冲时报告负参数索引。

土著客户与NVIDIA cuSOLVER 11.7.5.82头文件相配，与macOS SDK链接，通过折旧通用电话CUDA图重播和被拒绝的维度核实了FP64高因数分数和两个右侧。X API 也传递了 FP32 137 × 137 矩阵，其中RTX 3080, 右侧为 131 , 相对于该输入的已知系数和解决方案没有误差。 64-bit API 参数在缩小到内核尺寸之前经过检查。 系数内核使用一个线程块。 大矩阵的性能不具有特性。求解器控件及其装入模块必须通过图重播保持实时。 [硬件测试](../tests/cusolver_cholesky.c) / [NVIDIA cuSOLVER 12.9.2](https://docs.nvidia.com/cuda/archive/12.9.2/cusolver/index.html)

真正的 S/D `potrfBatched` 和 `potrsBatched` 入口读取设备指针阵列。 乘数报告每个矩阵有一个单独的轴状状态。 解密接受一个右侧，并报告一个设备状态。 RTX 3080 固定点覆盖精度、 单输入、 增长和单手边限制的上下两个系数。 [棒极了的考尔斯基测试](../tests/cusolver_cholesky_batched_gpu.c)

Complex C/Z Cholesky 使用相同的打印和通用 X 界面，并添加复杂的分批计数和解析。 RTX 3080 回归检查在三角方向和精确度中都包含 Hermitian conjugation。 键入和 X 解答覆盖多个右侧。 Batched 解答接受一个右侧。 工作区查询返回零。 [复杂的考尔斯基测试](../tests/cusolver_complex_cholesky_gpu.c)

<a id="cusolver-dense-lu"></a>
### cuSOLVER 密度LU

输入 `cusolverDn{S,D,C,Z}getrf_bufferSize`、 `getrf` 和 `getrs` 调用本地 `sm_86` 内核。 X 和折旧的通用界面支持 S/D. GETRF 与 L 和 U 覆盖一个 MxN 列主要阵列。 它在设备内存中储存 `min(M,N)` 单行轴，使用 32-bit 型API 和 64-bit 通用 APIs 的指数。 传递空点阵列选择未引用的系数。单一矩阵报告`devInfo`的第一个零点。

GETRS 使用提供的平方 LU 系数覆盖多个右侧。 它支持 N、 T 和 C 操作。 没有换行的参数化输入可能是无效的。 GPU 检查了对流范围，之后再写给 B。 这两种操作都保留了领先的二极分位墙和向句柄流的路径工作。 工作区查询报告为零。 `cusolverDnSetAdvOptions` 接受 `CUSOLVER_ALG_0`。

与NVIDIA cuSOLVER 11.7.5.82头文件一起汇编的客户对RTX 3080中APIs打字、X和CPU引用的PA=LU和已知X进行了折旧。 测试使用了5 × 7 和 7 × 5乘数，用131右侧的方形解析，包括一个FP64 137 × 137系统和两个CUDA图重编。他们检查了事件排序的传输、 轴索引、 粘贴、 单轴和所有右侧都保存的错误设备轴阵列。 C/Z号官方头条测试通过了 N/T/C 号轴和 RTX 3080. [复杂的 LU 回归](../tests/cusolver_complex_lu_gpu.c) [硬件测试](../tests/cusolver_lu.c) · [NVIDIA XGETRF](https://docs.nvidia.com/cuda/archive/12.9.2/cusolver/index.html#cusolverdnxgetrf) 号未插入的 N 号解答

未修改的 NVIDIA 打字和 X 示例也与预期的解决方案运行，包括最终的 `cudaDeviceReset()` 调用。 输入的示例没有使用轴线。 X 示例使用了部分轴线，并返回 `info = 0` 和 `[3, 3, 3]`。 [键入示例](https://github.com/NVIDIA/CUDALibrarySamples/blob/6b378d54ad7dad3ce79b84339189b2c403582fd9/cuSOLVER/getrf/cusolver_getrf_example.cu) 和 [X 示例](https://github.com/NVIDIA/CUDALibrarySamples/blob/6b378d54ad7dad3ce79b84339189b2c403582fd9/cuSOLVER/Xgetrf/cusolver_Xgetrf_example.cu)。

<a id="cusparse-spmv-hardware-validation"></a>
### cuSPARSE SpMV 硬件验证

测试共进行了7个CSR和CSC配置，输出为1,543。FP32的最大绝对误差低于1.53e−7和FP64,与5.56e−15的双精度累积相比低于CPU。测试涵盖32/64-bit阵列，这些阵列有独立宽度、零和一基指数、长空压缩段、转换乘法和非零beta。设备端标量被上传到一个无阻隔的流上，消耗在另一个流上，并随后按事件顺序进行回溯。 在输入前拒绝了一个小目标、 重复输入和输出以及无法读取的卡路里。 被钉住的 NVIDIA CSR 样本也在不修改源码的情况下建立和运行。 它无条件地分配了所报告的工作区，所以 Runtime 返回成功，并且为 `cudaMalloc` 零字返回一个空指针。 [SpMV 测试](../tests/cusparse_spmv.c) · [NVIDIA CSR样本](https://github.com/NVIDIA/CUDALibrarySamples/blob/6b378d54ad7dad3ce79b84339189b2c403582fd9/cuSPARSE/spmv_csr/spmv_csr_example.c)

<a id="cusparse-spmm-hardware-validation"></a>
### cuSPARSE SpMM 硬件验证

macOS 库导出 53 下使用日刊 448 公职 cuSPARSE 12.5.10.65 头文件。 使用头文件检查的客户端已编译 5,967 7个组合中的结果 RTX 3080. 双精度的最大绝对差异 CPU 参考文献 1.50e−7 下使用 FP32 和 4.45e−16 下使用 FP64 ,并进行整数。这些案例覆盖了A级广播、B级广播和配对输入的分批内容。它们还检查了独立的传输、行和列的布局、布局、空的 CSR , 0 beta 与 NaN 目标相匹配，设备端标量在跨流事件之前被传输。超过输出批次和短端被拒绝。 CSR ALG3 复选时返回相同的字节。 NVIDIA CSR SpMM 样本已编译并传递，且未对源进行修改。 [SpMM 测试](../tests/cusparse_spmm.c) · [NVIDIA CSR样本](https://github.com/NVIDIA/CUDALibrarySamples/blob/6b378d54ad7dad3ce79b84339189b2c403582fd9/cuSPARSE/spmm_csr/spmm_csr_example.c)

<a id="cusolver-inversion-from-a-cholesky-factor"></a>
### cuSOLVER 从Cholesky 系数转换

`cusolverDnSpotri` 和 `cusolverDnDpotri` 颠倒了原因数正对数正对数矩阵，工作区查询返回 `n*n` 弧度元素。 RTX 3080 测试覆盖三角形和精度、 无阻隔流、 工作区界限、 零对角状态，并保存未使用的三角形和前位三角形。 [硬件测试](../tests/cusolver_potri.c)

<a id="cusolver-dense-qr"></a>
### cuSOLVER 密度QR

键入 `cusolverDnSgeqrf` 和 `cusolverDnDgeqrf` 路径因子加列主序矩阵在句柄流上。 它们将 R 和Householder 反射器写入 A , 并写入设备存储的系数和状态。 工作区查询返回零。 RTX 3080 测试对 CPU 重建和正弦化进行了高、宽空 FP32 和 FP64 矩阵的验证。 类型 C/Z QR 支持复杂的 FP32 和 FP64。`cusolverDnXgeqrf` 通用界面在 A、 tau 和计算类型匹配时，以零主机和设备工作区匹配实数和复数的内核。 64-bit 界面对设备内核 32-bit 索引限制进行维度验证。 复合 RTX 3080 测试检查重建、 均匀性、 对等级以及 A. S/D ORGQR 和 C/Z UNGQR 窗体 Q。RTX 3080测试系数高而宽，从所生产的GPUQ和R中重建源头，并核查Q正弦性、主要尺寸垫面和工作区。C/Z测试检查复合体的重建、部分反射计数、零反射计数、平板和对短工作区的拒绝。S/D ORMQR将存储反射器应用到带有left/right和N/T/C选择的加插式C。12 RTX 3080组合都针对明确的CPU Q。最大的错误是3.90e-7 (FP32)和8.89e-16 (FP64),C/Z UNMQR涵盖双方和所有三种行动，用正式头文件建造的测试镜像针对明显的复杂Q通过了12 RTX 3080。最大的绝对错误是3.63e-7 (C32)和4.97e-16 (C64)。[GEQRF 测试](../tests/cusolver_qr.c);[Xgeqrf 测试](../tests/cusolver_xgeqrf_generic_gpu.c);[复杂的 QR 测试](../tests/cusolver_complex_geqrf_gpu.c);[ORGQR 测试](../tests/cusolver_orgqr.c);[UNGQR 测试](../tests/cusolver_complex_ungqr_gpu.c);[ORMQR 测试](../tests/cusolver_ormqr.c);[UNMQR 测试](../tests/cusolver_complex_unmqr_gpu.c)。

<a id="cusolver-symmetric-and-hermitian-eigenpairs"></a>
### cuSOLVER对称和Hermitian eigenpairs(对称)

输入 `Ssyevd` , `Dsyevd` , `Cheevd` 和 `Zheevd` 电话和通用 `Xsyevd` 以本地语言运行环形雅各比旋转 `sm_86` 内核 cuSOLVER 控件流。内核读取选定的三角形，返回在 A 列中用可选的源码排序真实的源值。 RTX 3080 通过测试 108 对于三角形、向量和仅使用eigenvalue 模式、极端尺度、矩阵填充区和工作区不足的情况。 CUDA 12.9 头文件验证了 10 个输入和通用函数符号。 数字测试镜像通过顺序覆盖矩阵 64. 四个 order-64 运行中的最大常规剩余值 4.65e-7. 更大的矩阵和性能仍然需要硬件验证。

[GPU 测试镜像](../tests/cusolver_eigen_gpu.c) · [工作区和内核细节](CUSOLVER.md)

打印的 Jacobi 接口 `syevj` 和 `heevj` 运行 RTX 3080. 上的所有四种卡路里类型 FP32 测试镜像还运行了打字和通用分批界面、每个调用的两个独立矩阵、分类和未分类输出以及工作区不足。 打印的单矩阵操作可用剩余和扫描抓取器。 Jacobi 信息对象的交叉文本再利用目前返回错误。较大的批量仍需要硬件覆盖。

[雅各比硬件固定](../tests/cusolver_syevj_gpu.c)

<a id="cusolver-symmetric-indefinite-factorization-and-solve"></a>
### cuSOLVER 对称的无限期乘数化和解答

S/D/C/Z 键入 SYTRF 设备上上下三角形的入口系数。 Xsytrs 从该系数中解答并签名为 64-bit 轴。 矩阵尺寸和引线尺寸必须与设备内核的 32-bit 指数匹配。 复杂矩阵使用对称转换。 RTX 3080 测试用例验证了两个三角形的所有四种精度。它比较了输入系数，并签署了 2 × 2 点与加速，将32-bit 点扩展为 Xsyrs 的 64 比特，并检查剩余和垫面。 CPU 内核也覆盖 1 × 1 点和未稀释的系数化。 通用 Xsytrf 管道和未稀释的设备解决方案仍然需要硬件覆盖。

[GPU 系数和溶液固定](../tests/cusolver_sytrs_gpu.c) · [CPU 系数符](../tests/cusolver_sytrf_kernel_oracle.cpp) · [CUDA 12.9 cuSOLVER](https://docs.nvidia.com/cuda/archive/12.9.0/cusolver/index.html)

<a id="cusolver-legacy-svd"></a>
### cuSOLVER遗产 SVD

四个输入 `gesvd` 的常规和工作区查询支持 `m <= 32`、`n <= 16`和`m >= n`内实数和复数的柱状矩阵。 RTX 3080 测试检查了全位和低位输入、 `A/S/O/N` 矢量模式、 单值和重建、 `V^H` 版式和输出键。 在不协调的情况下，Jacobi 内核在 `rwork` 中存储 Gram 残留物。 NVIDIA 指定了该输出的剩余多直角。

[真实固定](../tests/cusolver_gesvd_gpu.c) · [复杂固定](../tests/cusolver_complex_gesvd_gpu.c)

<a id="cusolver-jacobi-svd"></a>
### cuSOLVER Jacobi SVD 卫星

S/D/C/Z Jacobi SVD常规及其分批变体运行sm_86单向迭代。分批的入境点接受32至32的矩阵，并支持未分类的单向三重体。 RTX 3080固定体运行所有四种类型，包括完全、经济且仅限价值的单一矩阵输出、未分批的批次、重建、添加的领先尺寸以及剩余和扫描诊断。CPU神谕也覆盖宽广和低级的矩阵。

[GPU 测试镜像](../tests/cusolver_gesvdj_gpu.c) · [CPU 质谱](../tests/cusolver_gesvdj_oracle_test.py) · [CUDA 12.9.2 头文件 ABI 固定](../tests/cusolver_gesvdj_official_abi.c)

<a id="cusolver-approximate-tall-skinny-svd"></a>
### cuSOLVER 约高个子 SVD

`S/D/C/ZgesvdaStridedBatched` 类型及其工作区查询用于有 `m >= n`、 等级选择、 可选矢量、 `info` 设备以及主机 `h_R_nrmF` 的列主要批次。 执行时遵循 CUDA 12.9 `n <= 32768` 和批次限制。 单向的 Jacobi 内核保留 A, 返回 V 作为列矢量。 调序式 `h_R_nrmF` 使用已签名的 `||U*S*V^H||F - ||S||F` 公式。正式的 cuSOLVER 12.9.2 ABI 编集，全部八个主机出口，CPU 参考实现和sm_86 cubin/launch-ABI 检查都通过。 12个 RTX 3080 案例验证了所有四种卡路里类型，完整和短排等级、仅限值模式、剩余部分和批量。 绩效和较大批量矩阵仍有待测量。

[GPU 测试镜像](../tests/cusolver_gesvda_gpu.c) · [工作区和内核细节](CUSOLVER.md)

<a id="cublas-triangular-solves"></a>
### cuBLAS 三角式解析

直接 TRSM 包括 S/D/C/Z. 组装变异体采用设备-驻留设备矩阵指针阵列。 RTX 3080 添加条目的测试涉及 left/right、 lower/upper、 N/T/C、 unit/non-unit 和 host/device alpha。 解决方案写入 B. 保护值检查覆盖前排嵌布和批量缺口。 [类型 TRSM 测试](../tests/cublas_trsm_typed_gpu.c)

S/D/C/Z 分批的 LU 参数化和解析设备矩阵指针的使用设备阵列。 RTX 3080 固定检查括号和未括号的系数化、 单批单数、 本地解答和使用正式头文件声明的复杂共和转换解答。 复杂的回归包括大尺度和小尺度的分划和分划。 [紧凑 LU 回归](../tests/cublas_lu_batched_gpu.c)

<a id="cublas-batched-qr"></a>
### cuBLAS 批量的 QR

S/D/C/Z `geqrfBatched` 设置并储存设备矢量中的家居器卡路里 `TauArray` 。 RTX 3080 QR 重建 CPU 全级、低级和零矩阵参考，以及领先分层、零批和参数诊断。 [cuBLAS 参考](https://docs.nvidia.com/cuda/archive/12.9.1/cublas/index.html#cublas-t-geqrfbatched) · [紧凑的 QR 回归](../tests/cublas_geqrf_batched_gpu.c)

<a id="cublas-batched-least-squares"></a>
### cuBLAS 分批最少的方形

S/D/C/Z `gelsBatched` 使用`m >= n`在把手流上使用家居器QR解决了非转接系统。它写了对A的乘数和C领先行的解算。 RTX 3080 固定线检查了全层最小平方的解决方案、剩余规范、同一批次中排位不全的矩阵、划线、空批量和状态输出。

[硬件测试](../tests/cublas_gels_batched_gpu.c) · [cuBLAS ABI](https://docs.nvidia.com/cuda/archive/12.9.2/cublas/index.html#cublas-t-gelsbatched)

<a id="cudnn-layernorm-and-rmsnorm-forward"></a>
### cuDNN LayerNorm和RMSNorm 前进

cuDNN 后端常规描述符接受 LayerNorm 和 RMSNorm , rank-2 通过 rank-5 激活，积极的不重叠步，FP32 算术和 FP32、 FP16 或 BF16 存储输入、 输出和折线等条件。 比例 shor 识别了已归正轴。 在训练中，统计形状可以在没有缩放时识别这些轴。 不带直线的推理需要明确的特性轴。Epsilon 描述符是FP32的标值

训练可以写出 LayerNorm 或 RMSNorm 的 RMS 反差。 两种模式都支持可选的线程、 添加布局和虚拟中间体。 轴的选择遵循操作图中的 shor 形状。 CUDA Graph记录了以约束的 epsilon 值执行。

RTX 3080 后端测试比较 2,100 双精度输出元素 CPU 四个配置的引用。 257-element 非最终正常化轴线、添加的投入和产出、未触及目的地的负面环球、 RMSNorm → ReLU 使用虚拟中间体的图形，以及 LayerNorm CUDA 镜像重放。 NVIDIA cuDNN 前端 v1.33.0 生产 552 经核实的产出 26 配置为 cuDNN 9.28.1 头文件。 测试覆盖 FP32 , FP16 和 BF16 启动、训练统计、推理、单轴和多轴、独立的松动缓冲区和护板。 [后端测试](../tests/cudnn_norm.c) · [前端测试](../tests/cudnn_norm_frontend.cpp) [NVIDIA 正常化图 API](https://docs.nvidia.com/cudnn/operations/Normalizations/)

<a id="cudnn-layernorm-and-rmsnorm-backward"></a>
### cuDNN LayerNorm和RMSNorm 向后

后端图形使用LayerNorm 保存的远端密码 FP32 平均值和逆差，RMSNorm 保存的逆向 RMS 分母。 标准向后描述符使用 X 和 DY 并写入 dX。 当提供缩放时，它也可以写入 dScale 和 dBias。 一个 GPU 内核为 dX 减少每行，另一行为折叠梯度减少。

内核使用 FP32 算术，包括 FP32、 FP16 和 BF16 存储。 它们接受 rank-2 的 rank-5 激活，并使用正不重叠的步数和单轴或多轴。 该计划可以将变量包中传递的或由前端节点生成的已保存的统计数据作为同一操作图中的虚拟 Exrons。 此路径需要为后向计算保存统计数据。

RTX 3080, 后端 C 测试比对 5,831 输入梯度和 545 扇形梯度，相对于 CPU 引用。 它覆盖 257-feature LayerNorm 与 CUDA 图重播、 压缩 RMSNorm 统计数据和 137-row RMSNorm 折形减小。 被拒绝的别名保存了整个输入和输出缓冲。NVIDIA cuDNN Frontend v1.33.0 测试运行26 前向后向图，有cuDNN 9.28.1头文件，包括FP32、FP16和BF16、虚拟保存统计数据、多功能轴和未缩放输入梯度。 [后端测试](../tests/cudnn_norm_backward.c) / [前端测试](../tests/cudnn_norm_backward_frontend.cpp) [NVIDIA 正常化图 API](https://docs.nvidia.com/cudnn/operations/Normalizations/)

<a id="cudnn-scaled-dot-product-attention-forward"></a>
### cuDNN 级点积注意向前

统一的后端 SDPA 描述符在 `[batch, heads, sequence, depth]` 中取自 rank-4 Q、 K、 V 和 O 顺序。 它支持积极的不重叠的步态、 不同的查询和关键值序列长度以及不同的 Q/K 和 V 深度。 查询头必须由 K 和 V 头数进行切换。 感应器存储可以是 FP32、 FP16 或 BF16 , 点数产品和Softmax算术使用 FP32。缩放是可选的( 默认为 1.0 ) , 可以通过数值传递或绑定到设备端标量。 Paired INT32 / INT64 查询和键值长度 10 应用每个批次的挂式。 嵌入的对角带面罩支持左上和右下对齐，与可选的左侧和右边框对齐。 右下对齐可以使用固定序列长度或每批次设备长度。由于水槽不存在或禁用，完全遮盖的行产生零输出和负无限的日志和表达。

嵌入的评分图可以在QK尺度之后和可选的对角带遮罩之前添加 rank-4 偏差。 每个偏差轴可以匹配分数的振幅或播放单吨。 偏差可以使用 FP32 或相同的 FP16 或 BF16 存储 Q。 连接的内核将偏差添加到每个键盘上，并保留固定的共享存储。完全遮盖的瓷砖即使发生于可见钥匙之前，也造成零重量。

操作可以直接或通过嵌入软式描述符返回 FP32 自然对数 LSE。 嵌入描述测试还暴露了 base-2 LSE、 行数和指数数。 内核使用128-key 瓷砖和恒定共享内存的在线软式。 CUDA 图捕获和重播期间，句柄流和输入连接会被保存。 此表面覆盖密、 挂式、 因果和滑动窗口前向关注。嵌入的对角带面罩使用数值边框和副值负无限填充。 种子Bernoulli的退出接受设备 INT64 种子和抵消以及可选的 FP32 RNG 倾弃。 任意分数修改、 标注或块状偏移以及 FP8 仍然在统一的前方表面之外。

RTX 3080 测试比较了 FP32 后端和 NVIDIA 前端 v1.33.0 FP16 / BF16 的结果，从存储的输入中创建了双精度 CPU 引用。 测试使用 257 关键位置，组合了 K 和 V 头数，添加了长高、 统计和 CUDA Graph在重塑输出后重放。后端测试还应用了 144-wide 值 stror、 省略比例尺、 设备比例尺和不完全的操作描述符。 掩码测试包括固定和可变序列长度、 较短的 KV 序列，带有完全遮蔽的查询行、 逆向两个操作子图，以及在任何输出写入前拒绝限定填充。官方前端统一测试还覆盖 FP16 关注，带有 FP32 广播偏差和全面遮盖头，BF16 关注，带有 BF16 偏差，加上一个因果带。 它们检查了直接执行期间的前方输出和日志总和以及 CUDA Graph重播。 FP16 案例还验证了行数和指数数。 [测试源](../tests/cudnn_sdpa.cpp) · [NVIDIA 后端图 API](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.28.0/api/cudnn-graph-library.html#cudnn-backend-operation-sdpa-fwd-descriptor)

<a id="cudnn-backend-softmax-and-composite-attention-forward"></a>
### cuDNN 后端Softmax和复合注意向前

独立后端Softmax描述符沿斜面 rank-4 至 10 的最后一个轴进行常规化。 它接受独立的 FP32、 FP16 或 BF16 输入和输出存储，并使用 FP32 算术。 可选 FP32 行输出包括自然或 base-2 日志总和、 最大和移动指数总和。一排负无限产生零概率和指数总和，最大和日志总和为负无限。

独立和嵌入的Softmax接受一个可选的 FP32 汇散点和形状`[1,Hq,1,1]`。 每个汇会为其头部的正常化添加一个登录。 它有助于 LSE、 最大行和移动的指数和对引力输出的零值贡献。如果有限的水槽是一行中唯一可见的登录，则其值为最大值和LSE, 移动的指数数是1。负无限的水槽贡献了零重量。 [NVIDIA关注统计](https://docs.nvidia.com/cudnn/operations/Attention#score-side-outputs-score-max-score-sum-exp)

后端 C 测试覆盖已投出 I/O 和统计绑定。图重放还读取同一设备缓冲的汇值。 RTX 3080 测试覆盖 FP16 和复合体 FP16 / BF16 关注通过 NVIDIA 前端 v1.33.0. 他们比较产出， LSE ,列数和指数数字对准 CPU 参考文献。综合案例结合了广播 FP32 偏差，在水槽为唯一可见的登录点的行。 [后端测试](../tests/cudnn_graph.c) · [前端测试](../tests/cudnn_sdpa.cpp) · [NVIDIA Softmax描述符](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.28.0/api/cudnn-graph-library.html#cudnn-backend-operation-softmax-descriptor)

<a id="cudnn-scaled-dot-product-attention-backward"></a>
### cuDNN 缩放的点积关注向后

后端 SDPA 后向描述符消耗 Q、 K、 V、 预存的 O 和 FP32 自然log LSE 以及即将到来的 dO。 它生成了 dQ、 dK 和 dV , 积累了 FP32 和 FP32、 FP16 或 BF16 温度存储。 所保存的 shor 可以是同一训练图中前方节点的外部或虚拟输出。直接消耗前方节点 base-2 统计数据的后方节点被拒绝。 组合头、 配对序列长度和嵌入的因果或滑动窗口面具使用前方几何。 对于退位，后方内核会从同一种子中重新生成成远端菲力克斯面具并进行冲销。3个 GPU 内核使用平铺概率重计来收集每个梯度，并且除图形的虚拟反射器外不再使用额外的执行工作区。

RTX 3080 后端测试用双精度引用来检查三个梯度。 FP32 训练图使用 137 查询和 257 KV 位置，将 K/V 头数分开，虚拟 O 和 LSE。 FP16 使用外部保存的张量和因果滑动窗口。 BF16 将一个图的前向和后向与变量长度、 底向窗口和 144-wide 值张量合并。所有三个检查板条和CUDA图都与预期的内核重放。

NVIDIA 前端 v1.33.0 应用程序可以使用 cuDNN 9.28.1 头文件调用 `Graph::sdpa_backward`。 计划者检查扩大的图形操作、 高频类型、 形状、 边缘和每批配对限值，然后将支持的构成降低到三个后端内核。 FP32 由前端约束的中间输出包含人口，包括行衍生物和可选的 dQ 累积器。支持的训练图表包括FP16和BF16 MHA 和 GQA, 密集和因果关系，底极滑动窗口和配对的设备序列长度。 四个前端回归器从官方前端入口处再利用 GPU - 生成的 O 和自然对数 LSE。 它们比较 dQ/dK/dV 与双精度 CPU 引用，然后检查 CUDA Graph重播。BF16 确定性案例还比较了直接执行和捕获执行之间的完全梯度缓冲位位。种子退步回归验证了 RTX 3080. 后端测试中的掩码、前方结果、梯度和 CUDA 图重放。 后端测试练习了一个设备来抵消变化，并将掩码与独立的 Philox 引用进行对比。 与 NVIDIA cuDNN 的种子到映射对应是不经过核实的。复合后向路径接受可播放的添加偏差，并可以将未标分梯度减为可选的 dBias 输出。 前端 FP16 测试将 O 和 LSE 从复合执行从 GPU 向后传递。 它检查 Q/K/V 梯度、 dBias、 输出卫士和 4 点 CUDA Graph重播。一个单独的前端箱子提供从United GPU前方内核中保存的O和LSE。

直接后端 SDPA 后向描述符也接受嵌入的偏差 ADD 和 `CUDNN_ATTR_OPERATION_SDPA_BWD_DBIAS_DESC`。 本地的 dBias 输出与 dQ 存储类型一起包装行主体。 它保留了两个序列轴，并减少了由偏差所播放的批次轴和头轴。FP16试验使用一个带有虚拟O和LSE的单向后向计划，对照CPU参考文件检查dQ/dK/dV和分批减少的dBias,并核实五个捕获的GPU内核和重播。

直接后向描述符接受每个头 FP32 水槽和 dSink 10。 两种后向路径都使用保存的吸收水槽的O 和 LSE 来计算 dQ、 dK 和 dV。 直接描述符返回软式max 衍生物 `-sum(exp(sink - LSE) * dot(dO, O))`。 被钉住的前端 v1.33.0 复合图明显减少了正值产品，而规划器保存了该图的算术。 [NVIDIA 原为dSink减少数](https://docs.nvidia.com/deeplearning/cudnn/latest/fe-oss-apis/attention/sdpa_bwd_sm120.html) · [前端 v1.33.0 源](https://github.com/NVIDIA/cudnn-frontend/blob/v1.33.0/include/cudnn_frontend/node/scaled_dot_product_flash_attention.h)

RTX 3080 测试比较了 dSink 和 dQ/dK/dV 与 CPU 引用的路径和重播所捕捉的内核。 复合测试还检查了 dBias 并使用 GPU 前方图生成的 O 和 LSE。

标记的抵消和任意的分数修改仍然不在此覆盖范围之内。 [SDPA 测试](../tests/cudnn_sdpa.cpp) · [NVIDIA 后端图 API](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.28.0/api/cudnn-graph-library.html#cudnn-backend-operation-sdpa-bwd-descriptor)

<a id="cudnn-legacy-optensor"></a>
### cuDNN遗产 OpTensor

FP32 OpTensor 遗留路径在控管流上运行 ADD、MUL、MIN、MAX、SQRT和NOT, 并有rank-4和rank-5 张量和广播维度。 RTX 3080 检查覆盖了所有6个操作和alpha/beta 缩放。 AddTensor、ScaleTensor和SetTensor 遗留路径在控管流上运行了FP32 更新。AddTensor 也接受匹配 FP16 或 BF16 输入为 FP32 算术。ScaleTensor 支持 FP16 和 BF16 原地缩放，SetTensor 使用 FP32 主机标量填充 FP16 或 BF16 输出。 Rank-4 RTX 3080 测试覆盖已覆盖的广播、比特精度输出与 CPU 参考值、 保护值和 0 beta的无限制旧 C。FP16 和 BF16 测试还覆盖 SetTensor、ScaleTensor 的独立步幅和保护区。 FP32 测试还覆盖投出输出和本地缩放。 版本查询 `cudnnGetCudartVersion` 返回链接的 Runtime 版本。 [OpTensor 测试](../tests/cudnn_op_tensor.c) · [电源公用事业](../tests/cudnn_tensor_utilities.c)

<a id="cudnn-api-coverage"></a>
### cuDNN API覆盖率

x86_64 库全部导出 239 6项审计中宣布的公共职能 cuDNN 9.28.1 支持的操作、数据类型和布局说明如下。 [出口审计](../tests/audit-cudnn-exports.py)

### cuDNN Frontend 执行时形状覆盖

NVIDIA cuDNN Frontend v1.33.0 测试使用 FP32 构建一张操作图，声明形状为
M/K/N = 9/5/7，A/B/Y 行跨度为 8/9/10。同一计划还执行了较小的 3/4/5
形状（行跨度 6/7/6）和较大的 18/6/8 形状（行跨度 9/11/12）。
图的计算为矩阵乘法 → 加偏置 → ReLU。覆盖参数为图输入、虚拟中间张量、偏置和输出
分别提供形状与步幅。三个形状在 RTX 3080 上的结果均与独立 CPU 参考相符。

此路径在构建图时启用 `CUDNN_ATTR_OPERATIONGRAPH_IS_OVERRIDE_SHAPE_ENABLED`
（属性 805），然后在执行时传入对应张量 UID、形状和步幅。NVIDIA 的
[动态形状和内核缓存文档](https://docs.nvidia.com/cudnn/latest/utilities/dynamic-kernel-cache/)
分别说明执行时覆盖和构建时动态形状的接口约定。

工作区大小随运行形状变化。计划的静态
`CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE` 对声明的基础形状报告 1024 字节；
较小形状需要 512 字节，较大形状需要 2048 字节。取消覆盖后，基础形状的查询和
执行恢复为 1024 字节。每次调用都应按实际形状查询并分配工作区。

较小形状捕获为包含三个节点的 CUDA Graph，并重放两次。第二次重放由另一条流更新
输入矩阵，图所在的流等待 CUDA 事件后再执行。两次重放均匹配各自的 CPU 参考结果，
输出保护区及行填充保持完整。重放沿用捕获时的形状。

未知或重复的 UID、维数或步幅的秩不匹配，以及少 1 字节的工作区均在修改输出前被拒绝。
结果覆盖 RTX 3080（`sm_86`）上的这个 FP32 图。通过
`CUDNN_FRONTEND_CPPFLAGS` 指定官方 cuDNN Frontend、cuDNN 和 CUDA 头文件后，
运行 `make -C cuda test-cudnn-dynamic-shape` 复测。
[测试夹具](../tests/cudnn_dynamic_shape.cpp)

### cuDNN Frontend 动态形状内核缓存

用 `CUDNN_ATTR_OPERATIONGRAPH_IS_DYNAMIC_SHAPE_ENABLED` 构建的图可以在同一
CUDA 上下文中共享显式 Frontend `KernelCache`。计划定稿时从随包 cubin 解析所需的
逐元素和 Bernoulli 内核句柄，按内核 ABI 缓存。每份计划各自保留张量形状和工作区。

RTX 3080 上，五份独立构建的 FP32 NEG → ReLU 图均匹配 CPU 参考，输出保护区和
行填充保持完整。两个连续形状共用第一条记录。第一个带额外行跨度的形状新增第二条，
后续同类布局复用该记录。Backend 的引擎配置查询在插入前报告未命中，插入后报告
命中。两个线程用各自的 cuDNN 句柄和流，共享同一个已定稿的缓存，修订号保持不变。

整份引擎配置的命中查询适用于全部内核都由该缓存管理的计划。混合图中的逐元素和
Bernoulli 内核也能复用缓存，其余算子沿用各自的执行路径。

官方 Frontend 的 `KernelCache::to_json()` 和 `from_json()` 使用带版本的 NVK
缓存格式。记录保存内核 ABI 和实际传给 CUDA 加载器的模块镜像 SHA-256。
新进程可以在创建 CUDA 句柄前定稿恢复的描述符，之后在构建计划时将内核绑定到当前上下文。
读取缓冲区过小时，Backend 返回所需容量。格式错误、未知版本或镜像摘要不匹配时拒绝恢复。

RTX 3080 跨进程测试保存了一个连续布局条目，新进程恢复后在另一形状上命中缓存，
输出和 CPU 参考相符。恢复时修订号为 0，新增带行跨度的内核后增至 1。
再次保存并恢复时，两条记录均可用。当前格式适用于此处所述的随包内核，
NVIDIA 专有缓存文件和运行时编译仍待支持。[测试夹具](../tests/cudnn_dynamic_shape.cpp)

<a id="cudnn-legacy-divisive-normalization"></a>
### cuDNN 遗留的分裂性正常化

`cudnnDivisiveNormalizationForward` 和 `cudnnDivisiveNormalizationBackward` 在 `CUDNN_DIVNORM_PRECOMPUTED_MEANS` 模式中支持 FP32 张量。 每个空间窗口都以输出站点的平均值为中心。 边界窗口被剪切到有效的输入上，而正常化则使用整个窗口的体积。 前方使用非以内输入作为它的分子。 向后计算输入值和平均梯度。

RTX 3080 固定值在两个不相连的 rank-4 版式上验证了 288 值，其最大绝对误差低于 2e-7。 它将输出与独立的 CPU 公式和两个有中心差异的梯度进行比较。 它还检查了输出填充区、 前方位置、 可选的平均梯度和从起始点开始的独立性。 CPU 测试还覆盖了 5, 级奇数甚至窗口和省略手段。参考投入反映了在NVIDIA ' s嵌入的 PTX 中观察到的方程式。执行原始 NVIDIA 库时没有通过 GPU 比较。 [硬件测试镜像](../tests/cudnn_divnorm_gpu.c) · [数值比较](../tests/check-cudnn-divnorm-gpu.py) · [CPU 质谱](../tests/cudnn_divnorm_cpu_oracle.c)

<a id="cudnn-legacy-fusedops"></a>
### cuDNN遗产 FusedOps

12 遗留的 FusedOps 入口支持 `CUDNN_FUSED_BN_FINALIZE_STATISTICS_INFERENCE` 的计划和参数包生命周期。 与官方头文件一起汇编的 RTX 3080 固定点包括空间和空间持久性 FP32 / 气流、 rank-4 和 rank-5 斜面布局、 独立的可选比例和偏差输出以及错误路径。 操作运行在手柄的流上，需要零调用器工作区。 其他 FusedOps 操作仍然打开。 [FusedOps GPU 回归](../tests/cudnn_legacy_fusedops_bn_finalize_gpu.c)

`cudnnBackendPopulateCudaGraph` 将最终计划记录为空的 CUDA Graph。 `cudnnBackendUpdateCudaGraph` 在保存图节点控点的同时，替换了同一计划和地形图的抓取指针。 逐点引擎将本地的 CUDA Graph支持做广告。 RTX 3080 测试由官方头文件重播 FP32 add/ReLU 进行，验证了拒绝的更新，并在销毁原始图表和计划后用更改的缓冲重播。通过重播保持 cuDNN 控件和缓冲区的活性。 测试还更新了克隆人，在源图及其计划引用发布后又重播第二代克隆人。 [原生图形回归](../tests/cudnn_graph_cuda.c)

遗留 Spatial Transformer 支持 FP32、FP16 和 BF16 的二维仿射网格与双线性采样前向和反向。theta 与 grid 使用 FP32，输入、输出及梯度张量按照空间变换器描述符保存。低精度路径使用 FP32 计算，并在写回时按目标类型舍入。RTX 3080 官方头文件回归覆盖矩形输入输出、NCHW 到 NHWC 采样、显式流、alpha/beta 缩放、写入前拒绝、精确边界、部分零填充采样、低精度梯度以及两种低精度存储。CPU 对照实现定义归一化坐标和零填充检查。NVIDIA 库边界行为和低精度逐位一致性仍未取得对照证据。[Spatial Transformer 回归](../tests/cudnn_spatial_transformer_gpu.c)

`cudnnQueryRuntimeError` 支持无标签 RAWCODE、 NONBLOCKING 和 BLOCKING 查询。 它报告完成了 FP32 遗留的空间持久性 BatchNorm 前方训练的溢出通过控管的诊断状态。 RTX 3080 回归包括非同步投票、 流切换、 读清和 BatchNorm 抓取和重播。 捕捉批次标准化内核时，省略了外溢量。 [Runtime 错误回归](../tests/cudnn_runtime_error.c)

CTC 支持FP32 形状 `[T,N,A]` 或等效的尾端- singleon `[T,N,A,1]` 的包装时间偏重数损失和梯度。 遗留界面级主机标签。 v8 界面读取选定流上设备内存的标签和长度。RTX 3080 官方标题测试与 CPU 标注有效 CTC 路径、覆盖重复标签和不同输入长度的 v8 CUDA 图回放和输出保护匹配。 [CTC 回归](../tests/cudnn_ctc_gpu_regression.c) / [NVIDIA CTC API](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.28.1/api/cudnn-adv-library.html#cudnnctcloss-v8)

GNN AggSimple 支持 FP32 SUM , MEAN , MAX 和 MIN 前向和后向 CSC 图表和 32- 或 64-bit 指数。 MAX / MIN 路径为后端通道保存获胜位置，并处理节点、边缘和交错特性。 SDK 选择第一个 CSC 连接位置，传播第一个纳尼特并使用位置 - 1 这些位置和边框政策没有供应商-库的比较。 [SUM / MEAN 回归](../tests/cudnn_gnn_agg_simple_cuda.c) · [MAX / MIN 回归](../tests/cudnn_gnn_agg_maxmin_cuda.c)

`cudnnGnnMhaGatForward` 运行 FP32 多头图注意 CSC 投入与 32-bit 或 64-bit 指数、可选边缘特征和面具，以及混合或平均头部。 RTX 3080 固定比较输出和分数 CPU 用于索引宽度和7个激活。 [GAT 前方测试](../tests/cudnn_gnn_mha_gat_cuda.c)

`cudnnGnnMhaGatBackward` 计算 FP32 节点、 边缘和注意量梯度。 RTX 3080 测试覆盖了绘图边缘、 退出、 上游注意梯度、 连接和平均头以及原子和确定工作区路径。 SDK 存储 `gradSmScores` 的两半的登录和概率梯度。 这些抓取值尚未与 NVIDIA 的启用相比。 [GAT 后向测试](../tests/cudnn_gnn_mha_gat_backward_cuda.c)

`cudnnGnnMhaGatV2Forward` 支持 FP32 具有相同的索引宽度、可选边距特征和Dropout,以及连接或平均头部。 RTX 3080 测试输出、 保存的活性矢量、 登录和软负载 CPU 参考实现，包括绘图边缘顺序和零度的单个目的地。非空端设置至少需要一个边缘。 FP32 后退使用已保存的激活和分数。 RTX 3080 测试将节点、边缘和注意量梯度与 CPU 包括原子和决定性的减少 CUDA 镜像重放。 初始化外部抓取的内核后再抓取一个呼叫。 SDK 使用两半 `gradSmScores` 的参数，以及预退出概率梯度。 NVIDIA - 对这些刮痕值和非无限投入的级别比较尚未确定。 [GATv2 前方测试](../tests/cudnn_gnn_mha_gat_v2_cuda.c) · [GATv2 后向测试](../tests/cudnn_gnn_mha_gat_v2_backward_cuda.c) · [NVIDIA GAT和GATv2](https://docs.nvidia.com/cudnn/latest/operations/gnn/mha_gat/)

遗留的 `cudnnMultiHeadAttnForward` 处理 FP32 推理，但不退缩。 它包括引力描述器创建、 配置、 查询和销毁，以及推理缓冲和重量查询。 RTX 3080 测试涵盖预测和偏差、 不转换配置、 剩余、 非默认序列轴、 变长、 剪切引线窗口和单项排查。 引力缓冲查询省略了训练保留大小输出。FP32训练支持装有time/batch/beam/vector序列且有一条波束和退位功能的功能。训练接受或启用 Q/K/V 预测，匹配预测的查询和关键宽度、输出预测和可选投影偏差。前进时保存调用器配置的备用数据中的中间数据。`cudnnMultiHeadAttnBackwardData`计算dQ、dK和dV。`cudnnMultiHeadAttnBackwardWeights` 以 ADD 或 SET 的后向数据计算启用的矩阵和偏差梯度。 RTX 3080 测试与官方头文件一起建立，用 CPU 的引用来比较身份和预测配置，包括两个独立的流、 保留再利用和推断。 [遗留物 MHA 测试](../tests/cudnn_attn_f32_gpu_regression.c) / [NVIDIA cuDNN 高级 API](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.28.1/api/cudnn-adv-library.html) [传统 MHA 训练回归](../tests/cudnn_mha_training_f32_gpu_regression.c)

亚赤道库支持毗连 FP32 深度因果 Conv1d 前向和反向 NHW 和 NWH 具有偏置和身份，或 SiLU 激活。 支持的内核大小为 2 – 8, 16, 32, 64, 128 和 256. 向后积累重量和偏差梯度。 NVIDIA - 头儿 RTX 3080 将前方结果和输入、权重和偏差梯度对比为a CPU 参考。它使用两个明确的流和检查保护值和拒绝的通话。 [NHW 回归](../tests/cudnn_causal_conv1d_gpu_regression.c) · [NWH 回归](../tests/cudnn_causal_conv1d_nwh_gpu_regression.c)

B2B 因果关系支持 FP32 , FP64 , FP16 和 BF16 ,带有投影宽度 2 – 32 和混音器宽度 2 – 256. 前方写出混音器+-skip 中间输出和 Gated 输出。 后向写进梯度，并累积重梯度和跳偏梯度。 参数梯度使用 FP64 下使用 FP64 投入和 FP32 用于其他输入类型。 RTX 3080 固定检查输出和所有四个梯度缓冲 CPU 参考文献，包括双流事件依赖性和两个 CUDA 镜像重放。 [B2B 前向和后向回归](../tests/cudnn_b2b_causal_conv1d_gpu.c) · [NVIDIA因果 Conv1d](https://docs.nvidia.com/cudnn/operations/CausalConv1d/)

介质 FFT 因果关系 Conv1d 转发用途 cuFFT 重叠添加为 FP64 算术 FP64 ,并 FP32 算术 FP32 , FP16 和 BF16 。它接受连续的批次频道时间输入。过滤宽度是从 128, 限制 4,096 下使用 FP64 , 8,192 下使用 FP16 / BF16 和 16,384 下使用 SDK FP32 路径上 sm_86 。序列长度必须用过滤宽度进行区分。 FFT 常规，在当前样本中启动零。 RTX 3080 测试涵盖所有八种 FP32 其他输入的宽度、最大大小、超过这些限制的拒绝、多通道输入和 CUDA Graph重放。 初始化模块和所需的计划在抓取之外。 Scratch 按流序分配和释放。

介质 FP32 反向覆盖了输入和过滤梯度。 RTX 3080 与官方头文件一起创建的固定点检查了 CPU 参考实现的多道插件，从 128 至 8,192, 的7个过滤宽度，以及冷抓拒绝和热计划重播。 [前进回归](../tests/cudnn_fft_causal_conv1d_gpu.c) · [向后回归](../tests/cudnn_fft_causal_conv1d_backward_gpu.c) · [NVIDIA FFT因果 Conv1d](https://docs.nvidia.com/cudnn/operations/FFTCausalConv1d/)

FP32 LongFFT 因果关系 Conv1d 支持相毗的张量的大小查询、前向和后向，其序列和过滤长度相等。 4,096 通过 8,388,608 开开 sm_86 。转发保存调用器配置的备用系统中的信号和过滤光谱。向后读取该保留区并写出两个梯度。 RTX 3080 将产出和梯度比作 CPU 详细引用 4,096, 测试两个流之间的事件依赖性，并重播一个温暖的 CUDA 图. 分别通过脉冲测试 65,536, 1,048,576 和 8,388,608. [LongFFT GPU 回归](../tests/cudnn_longfft_causal_conv1d_gpu.c)

传统 RNN 描述符的创建、配置、剪辑设置和查询支持 FP16、 FP32 和 FP64 数据描述符的主机端元数据。 排名 3 个 10 0 描述符圆行尺寸和长步，包括 ATen CTC 所用的时标形状。 [RNN 描述回归](../tests/cudnn_rnn_descriptor.c) = [梯度元数据回归](../tests/cudnn_metadata.c)

FP32 香草 TANH RNN 推理和训练支持标准算法、 1层、 1 方向、 双偏差和序列主控无包装数据。 官方标题训练固定检查序列输出、 隐藏状态、 输入和隐藏状态梯度，以及 ADD 和 SET 模式中的重量梯度。 它使用明确的设备长度、 描述符的长度和默认提供的完整长度。 引用测试包括零长度和添加序列。[TANH 推理](../tests/cudnn_rnn_tanh_f32_cuda.c) - [TANH训练](../tests/cudnn_rnn_tanh_training_f32_cuda.c)

`cudnnBuildRNNDynamic` 支持 FP32 `PERSIST_DYNAMIC` TANH 单向线层的推理，其序列长度固定。 NVRTC 汇编a CUBIN 专门用于当前 GPU 和迷你大便。 `cudnnRNNForward` 用于该微型批次的编译内核。 官方头文件固定测试重复构建、 小型批次匹配、 全长度序列输出和最终状态 RTX 3080. 动态路径使用 SDK NVRTC 编译器缓存。 标准 TANH 训练继续使用其预制内核。 [动态 RNN GPU 回归](../tests/cudnn_rnn_dynamic_f32_cuda.c)

LSTM 推断和训练支助 FP32 ,一个层，一个方向，双向偏移，没有投影，以及序列主控无包装数据。对于变量长度，通过设备序列长度矩阵。 SDK 其训练储备中的储存启动量，并通过 `cudnnRNNBackwardData_v8` 续续 `cudnnRNNBackwardWeights_v8` 。 RTX 3080 使用官方头文件创建的测试检查序列输出、最终状态、输入和状态梯度以及重量梯度。 ADD 和 SDK SET 模式。 [推理检验](../tests/cudnn_rnn_lstm_f32_cuda.c) · [训练测试](../tests/cudnn_rnn_lstm_training_f32_cuda.c)

`cudnnReorderFilterAndBias` 支持 rank-4 INT8x32 NCHW_VECT_C 描述符的 `CUDNN_NO_REORDER` 过滤选项。 RTX 3080 测试检查字节数、 直流副本、 输出守护器和无效的缓冲区域。 默认的排列和偏差重新排序仍然打开。 [过滤器重排序回归](../tests/cudnn_reorder_filter_gpu.c)

`cudnnDeriveNormTensorDescriptor`为四维或五维张量生成一个组参数形状，并将FP16 参数推广到 FP32。 `cudnnTransformFilter` 将rank-4 FP32 KCRS 和 KRSC 过滤器的斜面变换再使用，没有折叠。 RTX 3080 回归检查布局、 alpha/beta 缩放和拒绝重叠过滤缓冲。 [描述和过滤回归](../tests/cudnn_derive_filter_regression.c)

传统 Tensor Transform 支持 rank-4 和 rank-5 的 FP32、FP16、BF16 独立步幅及 alpha/beta 缩放。rank-5 使用独立的 96-byte v2 内核 ABI，同时保留原有 80-byte rank-4 v1 入口。RTX 3080 回归覆盖带填充的 NCDHW 步幅、源数据保持、目标空隙和三种存储类型的保护区。跨通道 LRN 运行 FP32 rank-4 前向和后向，使用独立的填充布局与奇偶窗口。FP32 rank-4 融合卷积使用 `IMPLICIT_GEMM` 和 ReLU，支持独立残差或与输出别名的残差。NVIDIA cuDNN 前端测试也覆盖混合存储的后端 TANH、SIGMOID、ELU 和 SWISH。[rank-4 Tensor Transform](../tests/cudnn_transform_tensor.c) · [rank-5 Tensor Transform](../tests/cudnn_transform_tensor_rank5_gpu.c) · [LRN](../tests/cudnn_lrn_reference.c) · [融合卷积](../tests/cudnn_convolution_bias_activation.c) · [前端](../tests/cudnn_frontend.cpp)

`cudnnIm2Col` 支持未分组的 rank-4 NCHW 张量。输入和滤波器可以使用匹配的 FP32、FP16 或 BF16 存储类型，输入步长可以独立设置，卷积计算类型为 FP32。函数按照输入存储类型写出紧凑矩阵，每行对应一个 batch/输出位置，每列对应一个输入通道和滤波器位置。RTX 3080 回归测试覆盖矩形滤波器、填充、步长、膨胀、两种卷积模式，以及三种存储类型的 CUDA Graph 捕获和重放。测试将矩阵与 CPU 参考实现比较，并将使用紧凑 OIHW 滤波器的矩阵乘积与独立直接卷积比较。尚未完成与厂商库的逐字节一致性验证。[Im2col 测试](../tests/cudnn_im2col.c) · [NVIDIA cuDNN im2col API](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.28.1/api/cudnn-cnn-library.html#cudnnim2col)

遗留的 ReduceTensor 支持 rank-4/5 ADD, MUL, MIN, MAX, AMAX, AVG, NORM1和NORM2, 使用零工作区，FP32计算，FP32 或 FP16 输入和输出存储。 在添加前一个输出的倍数之前，缩放以alpha乘以减少的结果。 MIN / MAX 从非缩放输入中选择索引。RTX 3080 测试覆盖 FP16 - to-FP32 和 FP32 - to-FP16 转换，FP16 - to-FP16 输出，负alpha和稳妥的步态。 后端削减继续使用 FP32 存储。 [混合减少试验](../tests/cudnn_reduce_half_float.c)

用于 MIN / MAX 会议纪要 SDK 可以返回一个无符号的 32-bit 按逻辑输出的索引，平整在降低轴上。 RTX 3080 检查覆盖了加长的步伐、多轴指数、连接和两种 NaN 模式。 SDK 选择连接最小平坦的索引和第一个传播模式中的 NAN。全- NAN 切片在忽略模式中以索引返回操作身份 `UINT32_MAX` 。指数缓冲布局和边际政策仍然需要对供应商库进行比较。 [NVIDIA cuDNN ReduceTensor API](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.28.1/api/cudnn-ops-library.html#cudnnreducetensor) · [减少试验](../tests/cudnn_reduce.c)

遗留的Dropout支持 FP32 rank-4/5 有独立进步的数以万计，前面罩的生成，后面面具的再利用和恢复 SDK RNG 状态。 SDK - 特定格式。 RTX 3080 回归校验 756 元素加长、 流转换、 状态恢复、 概率为零和缓冲。 遗留路径拒绝 CUDA 提交工作前进行图解采集。 [Dropout测试](../tests/cudnn_dropout.c)

BatchNorm Ex 训练和反向接口支持 `CUDNN_BATCHNORM_OPS_BN`，覆盖 rank-4 和 rank-5 的 FP32、FP16、BF16 数据张量。仿射参数、运行统计量和参数梯度使用 FP32 存储。实现复用现有训练内核，工作区和保留空间查询均返回零。RTX 3080 检查了两种 rank 的三个大小查询、前向输出、运行统计量，以及输入、scale 和 bias 梯度。融合激活和残差模式仍未实现。[BatchNorm Ex 测试](../tests/cudnn_batchnorm_ex.c) · [rank-5 回归测试](../tests/cudnn_batchnorm_rank5_gpu.c)

6 个遗留归一化函数支持 rank-4 和 rank-5 FP32 数据，使用标准归一化算法和一个分组。Scale/bias 与 mean/variance 描述符必须具有匹配的形状和步幅。3 个大小查询均返回零工作区和零保留空间。依据 9.28.1 官方头文件编译的测试覆盖按通道和按激活推理，以及按通道训练和反向，并在 RTX 3080 上对比 CPU 参考结果，包含 NCDHW rank-5 描述符。[归一化测试](../tests/cudnn_normalization.c) · [NVIDIA cuDNN 归一化 API](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.28.1/api/cudnn-ops-library.html#cudnnnormalizationforwardtraining)

3–8 维 Tensor Transform 描述符保存布局和变换参数。源 rank 匹配时，`cudnnInitTransformDest` 可生成 packed rank-4 或 rank-5 目标描述符。`cudnnTransformTensorEx` 支持 FP32 rank-4 和 rank-5 零填充与裁剪（alpha=1、beta=0），并支持沿用 Tensor Transform alpha/beta 缩放的 rank-5 无填充调用。rank-5 支持带独立正步幅的 FP32、FP16 和 BF16 D/H/W folding 与 unfolding。RTX 3080 测试覆盖 rank-4 和 rank-5 混合填充/裁剪、独立步幅、缩放、三种存储格式的 rank-5 D/H/W folding 与 unfolding，以及写入前拒绝无效调用。负填充按 SDK 裁剪处理，仍需与厂商库比较。[Tensor Transform Ex 测试](../tests/cudnn_transform_tensor_ex.c)

四个序列的描述符函数运行在主机和四轴版式和批量主轴长度的圆曲上。回归运行在无效的制导器路径中，并检查无效的长度和重复的轴使描述符完好无损。 [序列描述测试](../tests/cudnn_seq_data.c)

`cudnnSetCallback` 和 `cudnnGetCallback` 配置一个用于 SDK 错误诊断的全过程处理器。 手动处理器同步运行在配置锁外，可以重新输入 SDK 而不反复调回。 传递空处理器可以恢复 SDK 的默认行为，同时保存线性本地错误报告。 公开 - API 测试检查错误传送、 严重性掩码和在没有生成器情况下返回。 [调回测试](../tests/cudnn_error_callback.c)

`cudnnGetTensorSizeInBytes` 返回已配置的 FP32 阵列的地址范围，包括行或频道之间的空隙。 `cudnnSetTensor4dDescriptorEx` 在修改描述符之前检查尺寸和进度。 软性前向和后向以紧凑的 NHWC 版式传递。

遗留的 2D 集合描述符支持最大值、 最大值( 包括铺设和平均排除铺设)。 前向和后向运行在 rank-4 FP32 的 10个和 NCHW 的 10 个上下的和加上 NHWC 长。 RTX 3080 上的八个数字案例包括重叠的窗口、 斜面 2、 矩形窗口和底线。 与 CPU 引用的最大绝对差是 4.77e−7 ( 圆形 )。其它案例检查了两个最大 NaN 策略和事件。 窗口必须交叉输入。 输入和输出缓冲必须有断开的地址范围。 两种无效的形状调用都保持了输出完整。

传统 BatchNorm 推理使用调用者提供的均值和方差，支持 rank-4 和 rank-5 FP32 张量。RTX 3080 测试覆盖空间、空间持久性和逐元素模式、带填充的 NCHW/NHWC 与 NCDHW 数据、派生和显式参数步长、alpha/beta 累积、零 epsilon、零方差加正 epsilon，以及原地执行。六个 rank-4 案例每个检查 210 个输出，和双精度 CPU 公式的最大绝对误差低于 4.77e−7。新增 rank-5 回归覆盖派生的 1xCx1x1x1 参数描述符、FP32/FP16/BF16 存储和保护区。无效参数、缓冲区过小和不安全重叠会在写入前被拒绝。[FP32 硬件测试](../tests/cudnn_batchnorm.c) · [rank-5 硬件测试](../tests/cudnn_batchnorm_inference_rank5_gpu.c)

Rank-4 和 rank-5 BatchNorm 推理支持 FP16 数据配 FP32 参数，以及 BF16 数据配 BF16 参数。计算和主机缩放使用 FP32，输出按数据类型舍入。RTX 3080 回归检查 rank-4 的空间和逐元素模式、rank-5 空间模式、不同的填充步长、原地和非原地缓冲区，以及拒绝不匹配的输出描述符。[混合推理回归](../tests/cudnn_batchnorm_inference_mixed_gpu.c)

后端前方和后向支持 FP32, FP16 和 BF16 rank-4 计数器，具有正面的不重叠长步、 整形窗口和步态，以及不同的编程前和编程后方。 三种模式是最大集合和平均集合，与 disvisor 协议合并。 训练时，最大集合写着已签名为 8-, 32- 或 64-bit 窗口相对指数，并将其用于后向，或者从前方输入中重新计算获胜者。等值最大值选择行主扫描顺序中的第一个输入。 指数 stror 跟随输出形状，并随其自身步伐前进。 当分数值描述符属性代表整数时，支持它们。

RTX 3080 后端 C 测试将 364 前向输出和梯度值与 CPU 的分布引用进行对比，该引用贯穿六个配置，包括一个 CUDA Graph重放。 最大绝对错误是 2.98e−8. 测试核实的索引值和空洞，并证实一个大小不足的索引连接使两个输出缓冲都完好无损。NVIDIA cuDNN 前端 v1.33.0 执行三种模拟模式，然后是 ReLU, 检查 24 结果和八个最大指数。 分数再切换和内插仍然打开。 平均排除划线要求每个窗口交叉输入。 [NVIDIA 抽样](https://docs.nvidia.com/cudnn/latest/operations/Resampling/) / [后端验证](../tests/cudnn_graph.c) / [前端验证](../tests/cudnn_frontend.cpp)

FP16 和 BF16 路径使用 FP32 的算术和已申报存储类型的圆目的。 Tensor 大小查询和校验使用两字元素宽度。 RTX 3080 检查覆盖了双对齐的嵌入缓冲和全卫区。 后端 C 匹配了全部 520 前方存储的值和位渐变值，包括两个格式的索引最大集合和 CUDA 图重放。NVIDIA cuDNN 前端 v1.33.0 匹配了 48 额外的低精度前方值和 16 最大指数。 遗留的 API 匹配了 480 测试的所有输出值和梯度值，包括 FP32 alpha/beta 缩放、 事件排序跨流执行，以及平均没有 X/Y 的后向。遗留的测试检查了混合型的拒绝，其中含有完好输出，双向连接，每个格式中最小的正次正常状态都保留了。其他图形操作员保留了它们各自的数据类型限制。 [遗产共享合同](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.12.0/api/cudnn-ops-library.html#cudnnpoolingforward) - [集合测试](../tests/cudnn_pooling.c)

遗留的 Exmor Nd 设置器和获取器接受 rank-4 和 rank-5 FP32, FP16 和 BF16 描述器。 包装设置器计算 NCHW / NCDHW 或 NHWC / NDHWC 步。 明确的设置器保留了调用器的步调。 集合 Nd 调用器配置和查询 2D 和 3D 窗口，并得出匹配的输出尺寸。 批量组合使用独立的深度、 高度和宽度窗口、 步态和垫线。后端重现支持不同的编织前和编织后，其最大索引在整个 3D 窗口中是一个行主偏移符。

在 RTX 3080, 18 遗留量和后端体积配置中，3,384 输出值和梯度值与 CPU 散射参考值对照，216 窗口-对应最大指数和 CUDA 图重放在所有三种存储格式中。 FP32 错误留在 1e−6, 和 FP16 和 BF16 值匹配的存储位数之内。测试范围包括包装和添加的 rank-5 版式、 描述性圆形以及拒绝 3D 描述性2D 输出描述性请求。 NVIDIA cuDNN 前端 v1.33.0 推断出 rank-5 输出形状，运行了 9个具有 216 校验输出值和 72 最大指数的前方配置。 其他遗留操作员仍受各自的级别限制。 [NVIDIA 集合描述符](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.12.0/api/cudnn-ops-library.html#cudnnsetpoolingnddescriptor) · [后端和遗产验证](../tests/cudnn_graph.c) · [前端验证](../tests/cudnn_frontend.cpp)



FP32 rank-4 和 rank-5 批量正常化训练计算正常化的人口差异和运行平均值的样本差异。向后计算输入、比例和偏差梯度，并可以重新使用或重新计算已保存的统计数据。空间-持久性模式使用与空间模式相同的减少值。 RTX 3080 使用的测试 255 空间个案中每个通道的样本，并覆盖每起活动的统计数据，有区别 alpha/beta 混合、精确的本地输出或输入梯度，以及 CUDA 连接独立流的事件。检查了四个案例 3,060 远期值和 3,588 梯度值，加上保存和更新的统计数据。相对于双精度的最大绝对错误 CPU 参考文献和有限差异如下： 5.22e−7. 需要不重叠正面产出和统计数字数以万计。 FP32 存储，如此大的偏移加上小的变异会影响缓存梯度。 FP16 和 BF16 数据支持 rank-4 和 rank-5 训练和落后 APIs 使用时 FP32 近似参数和统计。 RTX 测试覆盖使用 Ex 的训练 API、NCDHW rank-5 布局、两字节数据缓冲、输出和梯度值以及未触及的填充。[FP32 测试](../tests/cudnn_batchnorm.c) · [混合精度测试](../tests/cudnn_batchnorm_training_mixed_gpu.c) · [rank-5 测试](../tests/cudnn_batchnorm_rank5_gpu.c)

后端批次正常化推断遵循 NVIDIA cuDNN 前端 v1.33.0. 所使用的描述符合同。 它读取了所提供通道的正反标准偏差( `INV_VARIANCE_DESC` 输入)、 缩放和偏差。 它接受 rank-4 和 rank-5 FP32 输入和输出长不重叠的反射。 每个参数振标的等级与数据相同，频道范围 C 和所有其他轴的单吨尺寸。一个 C 客户端提交了 ReLU、 正常化和比例生成的 ADD 描述符，以反向依赖性顺序。 执行计划解决了虚拟的 10个，并将所有 CPU 的结果匹配在一个无阻断流上。 前端 C++ 客户端也匹配了 90 输出的 rank-4 正常化加上 ReLU 和 180 输出的独立 rank-5 正常化，包括铺设的长途和独立跨行参数。rank-5 节点需要零工作区。 客户端验证了一个大小不足的连接数据没有损坏目的地。 [NVIDIA 前端操作](https://github.com/NVIDIA/cudnn-frontend/blob/v1.33.0/include/cudnn_frontend/node/batchnorm_inference.h) / [前端验证](../tests/cudnn_frontend.cpp)

后端批次常规化训练前描述符支持 rank-4 和 rank-5 FP32 以每条通道的统计数字计数。 它需要 Epsilon 和可选的动力作为 FP32 主机在变量包中绘制卡路里。 它可以生成正常输出，保存平均和反标准偏差，并单独移动平均和抽样差异。 前端 v1.33.0 执行 rank-4 计划三次，有动力 0, 0.25 和 1. 计划中的推理节点消耗了节省的训练统计数据。 rank-5 案例使用嵌入的 Epsilon 将虚拟统计数据传送到后方。 3,600 数据产出和 36 与独立双精度对比的统计值 CPU 计算，最大绝对误差在下方 2.39e−7. 无法读取的主机电路标地址、 负 Epsilon 和超出距离的动向仍保持原样。 多 - GPU 同侪统计仍然开放。 [NVIDIA 前端操作](https://github.com/NVIDIA/cudnn-frontend/blob/v1.33.0/include/cudnn_frontend/node/batchnorm.h) · [前端验证](../tests/cudnn_frontend.cpp)

后端的批次正态向后退生成 rank-4 和 rank-5 FP32 Exclor 的输入、 比例和偏差梯度。 前端客户端发送了从训练前节到同一计划中的后向的默认和反向标准偏差。 它检查 2,094 梯度值与 CPU 双精度前向损失的中心差异，包括独立的梯度长和斜线。合并的前方、统计和梯度检查在 2.39e−7. 下有一个最大的绝对错误。 C 客户在无阻断流上运行可选的重计路径，提供主机 epsilon 并验证 12 梯度。 该测试拒绝在任何写作前的描述定稿和负 Epsilon 时缺失的统计和 epsilon。 [NVIDIA 正常化](https://docs.nvidia.com/cudnn/latest/operations/Normalizations/) · [前端验证](../tests/cudnn_frontend.cpp) · [后端验证](../tests/cudnn_graph.c)

独立遗留激活接口支持正步幅 rank-4 和 rank-5 张量的 FP32、FP16、BF16 sigmoid、ReLU、tanh、Clipped ReLU、ELU 和 Swish。RTX 3080 的 rank-5 NCDHW 回归覆盖六种模式和三种存储类型，共 18 个前向与反向组合，并与 CPU 参考值比较。测试不建立与 NVIDIA cuDNN 的逐位一致性。

<a id="versioned-driver-lookup"></a>
### 版本 Driver 查询

两个 Driver 个条目 ABIs 和 Runtime 查询共享 137 版本了 124 基名的条目。 版本阈值符合已公布的 CUDA 12.9 函数指针类型。 对于每个条目，解析的遗产和每行函数指针都匹配导出符号。测试过的 CUDA 12.9 客户端解决了正确的正则背景和流查询签名，使用每面线默认流启动一个内核，并检查 65 值和两个守护字。 同一客户端与捆绑的和 NVIDIA 头文件一起传递，每个头文件都是为遗留和每面线默认流编译的。 无法使用的功能的查询和新版本 API 版本返回一个空函数指针。从 API 版本 12.4, `cuFuncGetParamInfo` 报告参数从装入的 cubin 中抵消和大小。 Driver 支持只设抵消的查询。 匹配的 Runtime 调用解答注册主机功能。 RTX 3080 检查读取矢量内核的四个参数，1-, 2-, 3-, 4-, 5- 和 8-byte 遗留启动固定参数，以及集合内核的 168-byte 参数。

<a id="per-thread-default-stream-memory-and-launches"></a>
### 每行默认流内存和启动

CUDA 12.9 Runtime PTDS 线性、投放副本和字节填充条目选择了每条线索默认流。 Runtime 内核和扩展内核启动和流查询项选择了该串流为空控。 SDK 仍然使用一个 CUDA 所有人主机线和一个共享的 GPU 队列。

可选主机到设备副本在启动源之前将选中流的先前工作留存下来。 将主机到设备操作等待完成。 设备到主机操作在返回前完成，使用 GPU 中位器进行可选目标。 设备到设备复制件和设备填充可以记录在 PTDS 捕捉中。 需要主机访问或串流完成的呼叫拒绝捕捉选中的流。在 CPU 读取结果之前完成被钉住的主机填充。 遗留入口保留了它们现有的行为。 [NVIDIA 同步规则](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-runtime-api/api-sync-behavior.html) - [NVIDIA 默认流](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-runtime-api/stream-sync-behavior.html)

RTX 3080 检查覆盖置放、 保护线性传输和投放传输、 记录复制和填充节点、 捕捉孤立和独立普通和扩展内核启动。 完整的图形回归以两种默认流模式的官方 CUDA 12.9 头文件运行。 全部 27 PTDS / PTSZ 变量由这些头文件宣布的已经出口的 Runtime 入口都在库的符号表中。[Driver 测试](../tests/driver_proc_address.c);[Runtime启动试验](../tests/runtime_launch_config.c);[切入式复印测试](../tests/pitched_copy.c)

<a id="cuda-virtual-memory"></a>
### CUDA 虚拟内存

Driver 保留 GPU 虚拟地址，单独分配 64 KiB- granulal 设备- 本地物理存储，并通过 Vulkan 稀疏缓冲连接到兼容的 NVK 铸造器上。 设定区域开始无法访问。 Read/write 访问将物理页面捆绑起来，取消它们。RTX 3080 测试覆盖了两个映射的复制，使用这些设备指针运行一个 Cubain, 拒绝提交前的空白，异常的映射、 重新映射和处理寿命。 此设定将一个保留限制在 4 GIB。 仅读访问、 可分享控控控以及部分映射权限仍然打开。 额外的 GPU 测试将同时验证投影者暴露稀有别名的位置。 [硬件测试](../tests/driver_vmm.c)

<a id="driver-graph-dependencies"></a>
### Driver 图表依赖性

Driver 支持查询进出的附属关系，添加和删除边缘，以及检查 CUDA 12.3 通过 v2 入口。 Runtime APIs 显示相同的操作和边缘元数据。 图表可执行文件保持自己的依赖性快照。 RTX 3080 回归覆盖源编辑、循环和重复拒绝后的图回放，并精确去除注释边缘。 需要早期程序启动的边缘可以被检查和编辑。 图形即时化和可执行更新拒绝这些排程模式。 [Driver 测试](../tests/cuda_graph.c) · [Runtime 测试](../tests/runtime_graph_dependencies.c)

<a id="driver-and-runtime-fatbin-loading"></a>
### Driver和Runtimefatbin桶装载

装载器更喜欢 sm_86 cubin , 并且可以使用配置的 nvJitLink 工人来编译兼容 PTX。 Runtime 注册将选中的字节保留在当前的上下文中，并且将其装入沉着。 读者会检查全部申报的范围，包括覆盖多个可读映射的fatbin桶。

RTX 3080 测试使用 NVIDIA nvFatbin 12.9.82 生成 Z标准模式和 raw-LZ4 模式中的 PTX - 仅用cubin 和混合镜像。通过 Driver 文件、内存装载和 Runtime 登记检查向量加法结果和输出保护。 CPU 测试在绘图边界上运行错误的框和无法进入的内存。 [CPU 测试镜像](../tests/test_module_fatbin.py) · [GPU 测试镜像](../tests/module_fatbin_gpu.c)

PTX JIT 测试覆盖 Driver 模块负荷， Driver 链接和 Runtime 从内存和文件装入库。 全部 257 输出结果和两个卫兵匹配 RTX 3080. 模块和库加载返回动词 nvJitLink 通过调用器的封闭日志缓冲信息，包括书面长度。 回归测试完整和短时间的日志，检查文件的静态装入。 Driver 链接测试还检查导入返回镜像的字节是否保持不变。 PTX 内核通过 nvJitLink 12.9.86. 使用 38 无上限的登记册 29 使用时 `CU_JIT_MAX_REGISTERS=32` . " 零 " 请求产生 22 之后登记 nvJitLink 适用最小值 sm_86 。所有三个链接镜像都产生相同的整数结果。 RTX 3080. 模块装入和 Driver / Runtime 从内存装入库或文件也生成 29 登记册 32-register 上限和相同整数结果。 [JIT 选项测试](../tests/cuda_jit_flags_gpu.c) · [登记册限制测试](../tests/driver_link_max_registers_gpu.c)

<a id="cuda-driver-module-function-queries"></a>
### CUDA Driver 模块功能查询

`cuModuleGetFunctionCount` 和 `cuModuleEnumerateFunctions` 列出一个已装入模块可执行的入口。 `cuFuncGetName` 和 `cuFuncGetModule` 查询每个函数的名称和所有者。 RTX 3080 测试检查是否与命名的查找、 无效和残废控控点相一致，以及 CUDA 12.9 解答器版本的门。 [模块函数测试](../tests/driver_module_introspection.c)

<a id="cuda-driver-libraries-and-kernel-handles"></a>
### CUDA Driver 库和内核把手

`cuLibraryLoadData` 和 `cuLibraryLoadFromFile` 保留 cubin, Fatbin 或 JIT - 编译 PTX 用于不同背景。 `CUDA_MODULE_LOADING=LAZY` 使用 Driver 导入了一个模块，用于一个背景。 `EAGER` 也输入到库负载的活环境中，并在创建时准备以后的背景中。 本地内核查点和参数元数据可以在上下文现时之前提供。

`cuKernelGetFunction` 返回上下文所属函数。 A `CUkernel` 抛到 `CUfunction` 也与 `cuLaunchKernel` ,它选择了拥有清晰流的上下文。一个库的内核可以保存上下文重置。 `cuLibraryUnload` 发布其借用模块、功能和装置全球地址。 `cuKernelSetAttribute` 可以为设备设置动态共享存储限制。管理下的符号和主机通用表格仍然不支持。 [库测试](../tests/driver_library.c) · [解析器测试](../tests/driver_proc_address.c)

<a id="cuda-runtime-libraries"></a>
### CUDA Runtime 库

`cudaLibraryLoadData`和`cudaLibraryLoadFromFile`接受 Cubin、Fatbin和PTX, 并返回与 Driver API 共享的库控件。 应用程序可以通过 Runtime 绘制内核和查询上下文- 局域全局。 `cudaKernel_t` 可传送到 Runtime 启动和功能查询 APIs。 一个明确的流选择内核启动的背景。

`cudaGetKernel` 显示在编译器注册主机根后面的现有模块。 两种启动表格都保留相同的设备，并保留恒定的全局。 内核控管能维持 Runtime 上下文重置，并且能够解决新的上下文模块。 每一个设备动态共享的内存设置可以在库的寿命内重新设置，而函数级别设置则优先。 [Runtime 测试](../tests/runtime_library.c) / [注册全球测试](../tests/device_globals/runtime_device_globals.cu)

当串流抓取阻止卸载编译器登记时，Runtime报告抓取错误并保留其余模块，这样调用器可以在抓取结束后以相同的注册方式重试。 注册的主机根在清理中无法使用。 [登记测试](../tests/module_fatbin_gpu.c)

<a id="cmake-client-using-the-cuda-sdk-compiler"></a>
### CMake 客户端使用 CUDA SDK 编译器

CMake 4.5.1 创建本地 x86-64 Mach-O 客户端 SDK 编译器和严格的未定义符号检查。 CUDA - 语言路径也配置了真实的Clang 21.1.8 编译器标识和补丁 PyTorch v2.8.0 CUDA 发现模块。 它已装入 cuDNN 9.28.1 和所有匹配 513 CUDA 向量添加结果 RTX 3080. 递归 PyTorch v2.8.0 退出生成的构建目标 CUDA , cuDNN , NVRTC 和 Python 已启用。 `torch_cuda` 目标已编译为 Hardshrink 和 Softshrink 编译单元并嵌入 28 和 56 sm_86 内核准确的 Mach-O 对象通过 ATen 硬化前向和后向测试 RTX 3080 连接到现有 C10/ATen 主机带。 [CMake 工具链探测器](PYTORCH-TOOLCHAIN.md)

<a id="cuda-device-globals-inside-cubins"></a>
### CUDA 设备在 CUBINS 内全局

sm_86模块的初始化和恒定数据在第一次 RTX 3080 启动和第二次 `{8, 5, 9}` 上返回了 `{7, 5, 8}`。测试演习的迁移、初始化负荷和持久性设备都写了下来。 NVK 模块-全球桥的Driver 模块在装入内核功能之前还用名称解决了可写入和恒定符号。 地址在模块卸载前仍然有效。RTX 3080 探测器检查地址和大小查询，部分写作，设备从恒定内存复制，卸载后拒绝。

Runtime 解析了 CUDA 编译器注册的可写和常数符号。 探测器验证大小和查询地址，同步和不同步的复制件，以偏移、 流顺序和内核访问两种默认流模式。 这些路径覆盖了被支持的 Cubain 区域存储的符号。 [设备全局探测器](../tests/device_globals/README.md)

<a id="cuda-driver-2d-memory"></a>
### CUDA Driver 2D内存

`cuMemcpy2D_v2`、`cuMemcpy2DAsync_v2`和`cuMemcpy2DUnaligned_v2`共享线性行版执行，并有单独的默认流 ABI 符号。 RTX 3080 测试由正式 CUDA 12.9 头文件练习字节和行偏移组成，添加 host/device 副本，3020 查找边界，PTDS/ PTSZ 分辨率和拒绝保护。 CUDA 数组和统一记忆端点仍然打开。 [ABI和硬件测试](../tests/driver_copy2d.c)

<a id="cuda-driver-16-bit-and-32-bit-fills"></a>
### CUDA Driver 16-bit和32-bit填充

`cuMemsetD16`、`cuMemsetD32`、`cuMemsetD2D16`、`cuMemsetD2D32`及其非同步表单写入线性设备内存。计数和宽度在元素中，行曲以字节表示。 RTX 3080 测试覆盖不匹配至四字的 16-bit 目标、 守备行布、 图捕获和重放以及遗留的 PTDS 和 PTSZ 解答器条目。 图解器返回元素中的原始元素大小和宽度。 [填充测试](../tests/driver_memset_16_32.c) - [CUDA 同步行为](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-driver-api/api-sync-behavior.html#memset)10

<a id="cuda-driver-3d-memory"></a>
### CUDA Driver 3D内存

`cuMemcpy3D_v2`和`cuMemcpy3DAsync_v2`,包括PTDS / PTSZ符号，支持线性host/device存储和byte/row/slice抵消。RTX 3080测试是用NVIDIA 12.9 Driver头文件制作的，试验的是圆形和孔径默认流，不同步传输，所有四个方向配对、垫子保镖和在虚拟模样行未修补时拒绝。 CUDA 阵列、统一模版和非零 LOD 副本仍留在此切片外。[ABI和硬件测试](../tests/driver_copy3d.c)号

<a id="cuda-runtime-3d-memory"></a>
### CUDA Runtime 3D内存

`cudaMalloc3D`、`cudaMemcpy3D`和`cudaMemcpy3DAsync` 接受投放线性内存，包括推断的复制方向、3D 偏移和每行预设流入口。 RTX 3080 回归在两种默认流模式中验证同步和非同步副本、边框和 CUDA 矩阵拒绝。 [硬件测试](../tests/pitched_copy3d.c)

`cudaMemset2D`, `cudaMemset3D`, 其无序和单轨变量，Driver `cuMemsetD2D8` 家族填充投影、 线性存储，但不覆盖行或切片粘贴。 在提交前验证后继范围，捕获的填充成为 CUDA Graph间距节点。 `cuGraphMemsetNodeGetParams` 和 `cudaGraphMemsetNodeGetParams` 查询一个符合二维参数布局的被捕获的填充。量子填充可以重放，它们的整片几何在这些抓取器中没有代表。 测试通过两个公开的 ABIs 查询相同的节点。 [筛选填充测试](../tests/pitched_memset.c)

<a id="curand-philox"></a>
### cuRAND 菲卢克斯

主机 `CURAND_RNG_PSEUDO_PHILOX4_32_10` 支持种子、 偏移、 流、 无符号的 32-bit 数据、 FP32 / FP64 制服 `(0, 1]` 和 FP32 / FP64 正常和日志正常。 RTX 3080 的结果匹配了独立的 Philox 已知的答案引用，并可在重置种子和偏移中复制。 测试检查样本意味着和差异，当标准偏差为零时保留 FP64 平均值。NVIDIA cuRAND 流的精确顺序未经核实。 [硬件测试](../tests/curand_philox.c)

<a id="nvrtc-optix-ir-and-pch-queries"></a>
### NVRTC OptiX IR和PCH查询

供应商编译员将 `--optix-ir` 转发，并通过 `nvrtcGetOptiXIRSize` 和 `nvrtcGetOptiXIR` 返回 OptiX IR。 它也传送每个程序 PCH 创建状态和所需的堆积大小。 CUDA 12.9.86 编译员测试在没有 GPU 启动的情况下检索 OptiX IR。 PCH 启用的请求共享了一名私人编译员及其销售商的堆积。供应商汇编器明确报告创建并随后使用内容不变的 6,930,432 字节 PCH。 CPU 测试还涵盖同时提出的请求和横跨叉段的会话隔离。 PCH - 使用二进制可以要求兼容的堆放地址，因此这一结果涵盖在一个留存的编译器实例中的再利用。 [OptiX 测试](../tests/nvrtc_extended_abi.c) / [PCH 测试](../tests/nvrtc_pch_artifact.c)

`nvrtcSetFlowCallback` 在 `nvrtcCompileProgram` 期间接收 NVIDIA 编译器的进度回调。 返回 `1` 取消 `NVRTC_ERROR_CANCELLED` 的当前编译。 回调有效有效载荷留在客户程序内，保留参数为无效。 回调必须遵循 NVIDIA 对重新输入编译器 APIs 的限制。 客户端还可以启用可选的 C++ `nvrtcGetTypeName` 帮助器，包括 Clang 和 GCC `NVRTC_GET_TYPE_NAME`。CPU 测试检查继续并取消。 RTX 3080 测试运行一个编译的 CUBIN, 安装回调，并验证所有 259 输出值。 [调回测试](../tests/nvrtc_flow_callback.c) / [RTX 测试](../tests/nvrtc_compile_run.c)

<a id="cuda-event-timing"></a>
### CUDA 事件计时

`cuEventElapsedTime`、`cudaEventElapsedTime` 及其 `_v2` 表格用毫秒测量 GPU 时间戳。 版本的 Driver 解答器从 CUDA 12.8. 中选择 `cuEventElapsedTime_v2` , 每个计时记录都提交共享 NVK 队列上的查询。 折叠时间调用返回 CUDA 状态，而记录或未记录或计时障碍事件的无效手势状态都处于等待状态。 屏蔽事件同步使用设备栅栏。跨流测量可包括在共享队列上的任何干预工作。

在RTX 3080,上，一个客户端根据NVIDIA CUDA 12.9 前置和反向间隔测量的标本进行了编译，在相同事件时获得零，并在排队的内存填充时观察到`CUDA_ERROR_NOT_READY`。 重新记录和销毁测试覆盖待查问题。 Runtime测试对内核、双流制片和消费序列进行计时，然后比较输出值和边界保护值。 队列需要 Vulkan 倍印支持。[CUDA Driver事件 API](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-driver-api/group__CUDA__EVENT.html) [Vulkan 时间戳查询](https://docs.vulkan.org/spec/latest/chapters/queries.html#queries-timestamps) [Driver 回归](../tests/driver_proc_address.c)

<a id="stream-ordered-memory-pools"></a>
### 流序存储池

Driver 和 Runtime 支持设备 0, 的默认和自定义集合，以及免费、 单池再利用控制、 保留和使用字节会计和修剪。 缓存区块是 Vulkan 设备分配。 提交的工作和推迟留存使用共享的 NVK 队列序列。 GPU 底部的内存一直被分配到最后可能的用途完成后。 明确的剪辑和 stream/event 同步回收已经免费完成。Runtime和Driver披露了13游泳池的呼声，包括CUDA 11.2 Driver搜索版本和每行默认流变体。

开 RTX 3080, 独立客户端已检查 16,384 GPU - 填充具有同一流再利用、事件排序的跨流再利用和普通分配留存的字节。 它还检查了池的选择、再利用控制、剪裁后的保留内存、高水标记，以及用实时分配的方式销毁池子后的清理。 NVIDIA CUDA 12.9 用于创建遗产和经传的每条线索模式的头文件。 IPC 和主机 NUMA 游泳池仍然开放。 [内存池 API](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-runtime-api/group__CUDART__MEMORY__POOLS.html) · [硬件测试](../tests/memory_pools.c)

<a id="cuda-graph-memory-nodes"></a>
### CUDA Graph内存节点

流捕获记录分配，从 `cudaMallocAsync`、 `cudaMallocFromPoolAsync` 和 `cudaFreeAsync` 中解脱出来。 应用程序也可以通过 CUDA 11.4 Driver 和 Runtime APIs 建立和检查分配和自由节点。 图形分配有一个稳定的设备地址。 SDK 在创建节点时保留其 NVK 支持，并在图形执行命令中更改地址 CUDA 的活性。执行程序可以在源图销毁后保留支持。 启动结束时的实时配置可以在图形之外读取或释放。 第二次启动需要完成逻辑自由或`AutoFreeOnLaunch`标记。 图表测量队列并在上次提交后收回不活动、 未作参考的缓冲。 保留为图形稳定地址的备份。各个拨款的推迟实物制图和实物缓冲别名仍未开放。

RTX 3080 测试验证了 16,384 GPU 字节，并配有跨流抓取的图形和清晰的图形，以释放另一个图形的分配。 它检查了节点参数的所有权、 丢弃源图后的有效性、 重放或不自动自由的功能、 验证缺少的主机绑定、 中止清理和上次空闲后保留零字节。 [CUDA图API](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-driver-api/group__CUDA__GRAPH.html) ° [硬件测试](../tests/graph_memory.c)

<a id="pytorch-c10-on-intel-macos"></a>
### PyTorch C10 英特尔 macOS

PyTorch 2.8.0 ' s CMake CUDA 发现预计为 nvcc 和 CUDA 工具包布局。 C10 验证项目导入 SDK ' s Runtime 库，并使用 PyTorch ' C10 目标建造 Mach-Olibc10 和 libc10_cuda。Darwin部分接受单一优先设备范围，不包括 Linux driver/NVML 集成和 CUDA IPC。两个上游的 C10 分配后端与正式 CUDA 头文件一起建造。

在 RTX 3080, 上，本地缓冲分配器使用图解专用池并两次重放矢量内核。 `cudaMallocAsync` 后端使用 C10 的跨流事件依赖性，在最后回溯同步前释放分配，并将保留内存减为零。 每个模式都用保护字校验 258 GPU 结果。一个单独的非同步图形测试捕捉到两个C10分配和一个免费，在两个自动自由重播中使用了剩余输出，并验证了 258 的GPU 保护结果。C10 释放输出后，预留的字节恢复为零。Darwin建筑用`expandable_segments:True`, 使用设备- 本地 VMM 来练习其正常的 C10 扩展定位器，并检查两幅生长的物理绘图，命令 GPU 工作，以及缓存回收。 [PyTorch C10 验证](PYTORCH-C10.md) ° [NVIDIA 流优先事项](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-driver-api/group__CUDA__CTX.html)

<a id="pytorch-cuda-toolchain-on-intel-macos"></a>
### PyTorch CUDA Intel macOS的工具链

本地DarwinName CUDA 规则使用 Clang 主机 ABI 兼容模式 PyTorch CUDA 对象和用于可执行文件、 dilibs 和捆绑的Darwin链接。The ABI 探针匹配五号 `TensorBase::const_data_ptr` 相对于苹果Clang C++ 对象的引用。 补丁 PyTorch 发现探测器装载 CUDA Runtime 和 cuDNN 并核实a 513-element GPU 矢量结果。

PyTorch 2.8 ' s `BatchNorm2d`训练选择cuDNN为毗连区和频道Last FP32 和 FP16 张量，并带有 FP32 参数和统计数据。 PyTorch 可选的补丁为 rank-4 BF16 训练添加了FP32 Affine Excors 相同的cuDNN 路径。为邻近等级、推理和省略了 apindue 参数的固定检查发送。每一次 RTX 3080 测试都比较 420 输出、 420 输入梯度、 缩放和偏差梯度，并用 FP64 CPU 的引用来更新运行中的统计数据。 前向和后向保留测试的布局和数据类型。 没有可选的补丁，PyTorch 保留 BF16 BatchNorm2d 的原版 CUDA 路径。[框架测试](../tests/pytorch-toolchain/pytorch_batchnorm_training.py) ° [补丁说明](PYTORCH-TOOLCHAIN.md#bf16-batchnorm-training-through-cudnn) PyTorch 2.8 CUDA 对象与x86-64 Mach-O `libtorch_cuda` dilib 和 Xcode 的经典链接(`-Wl,-ld_classic`)和 Mach-O 的经典基准(`-Wl,-no_fixup_chains`)连接。 本地的 Python 3.12 扩展程序启动了 RTX 3080, 并匹配 513 矢量结果。它核查了跨流事件和CUDA图重放，包括修改输入，以及所有四种卡路里类型，包括`gesvd`、`gesvdj`和`gesvda`。PyTorch ' s FP32 cuDNN后端变迁与504前方结果相对应，而CPU参考文献与之相对应。发动机提取保留了在原始图形控件释放后其引擎配置已经拥有的操作图。原生 PyTorch 元素自动地与设备工人的17 CUDA 梯度匹配。 FP32 cuDNN 演化训练与 504 输出、 378 输入梯度和 108 重量梯度匹配。 两名Python cuDNN 工人与 1,008 变化结果匹配，两名 cuSOLVER 工人与 6 个实数和复数的单数值匹配。 2个 PyTorch 主机线运行 FP32 矩阵产品，并通过经典的 cuBLAS 运行两种梯度。LU 解析测试将FP32、FP64、complex64和complex128.中的单个矩阵和批次的溶液、状态和两个梯度与CPU进行比较。 PyTorch cuDNN 前端端安装了密集的注意，配有分批的垫模、过量的缩放、FP32的削减和逐点操作。 导致注意使用行和列坐标、 包装整数比较前端和二进制选择来应用掩码。FP16和BF16的推理和训练匹配了CPU FP32中的因果和非因果关注参考，包括dQ/dK/dV.的Dropout训练也匹配了急切执行中的FP32和梯度引用以及CUDA图重播。 引用推理每个都使身份值矩阵的遮罩不被注意，然后检查该掩码的梯度。重播复制面罩和输出，同时推进 CUDA 生成器，两者都会发生变化。 非因果 cuDNN 测试还涵盖批次和头部播放的添加面罩、每批次和头部的不同偏差以及布林面罩。 FP16 和 BF16 前方、 dQ、 dK 和 dV 匹配 CPU 引用。 cuDNN 注意图解为完全遮盖的查询行返回零输出和 dQ。一组含有所有隐藏查询的批次还返回 0 dK 和 dV。 测试覆盖 FP16 和 BF16 , 并结合了完全遮蔽的行与急于退缩和 CUDA 图重放。 独立点减法和分数保留了 IEEE 行为。 PyTorch 的数学后端也匹配了 CPU 两种格式的引用。 [构建和测试](PYTORCH-TOOLCHAIN.md)

<a id="pytorch-aten-hardshrink"></a>
### PyTorch ATen 硬片

PyTorch 2.8.0 公开的 C++ `at::hardshrink_out` 跑着 RTX 3080 通过生成 CUDA 上游调度员 ATen 执行情况以及其 TensorIterator CUDA 内核。 测试使用预分配 CUDA 推进器和已核实 1,025 毗连和 129 跃进 FP32 外加保护值。 `at::hardshrink_backward_out` 调度员通过了相同的形状，包括阈值和非无限的大小写。 带线直接操作预分配输出变量。 [构建和 GPU 测试](PYTORCH-ATEN.md)

<a id="pytorch-aten-jiterator"></a>
### PyTorch ATen 弹簧器

Darwin LazyNVRTC 补丁加载 SDK Driver 和 NVRTC 变性者。 A PyTorch 2.8 C++ 上游带线电话 `CompileAndLaunchKernel` 使用 TensorIterator 和 C10 分配。 RTX 3080 输出匹配独立 CPU 相连、投影广播和双输出的值 FP32 3个缓存程序 `sm_86` cubin 没有重写它们。 这验证了 ATen 客户端路径及其缓存。 PyTorch CUDA 建筑和皮顿的装订仍然开放。 [构建和 GPU 测试](PYTORCH-ATEN.md)

<a id="runtime-launch-and-function-attribute-boundary"></a>
### Runtime 启动和函数归属边界

`cudaLaunchKernelExC` 接受一个已注册的内核和没有属性或 `cudaLaunchAttributeIgnore` 的标准流配置。 已知的 CUDA 启动属性不被支持；未知的 IDs 和无效的配置被拒绝。 `cuFuncGetAttribute` 仅报告由 Cubin 元数据和设备限制建立的值。 `cudaFuncGetAttributes` 合并了这些查询，如果无法建立所需的字段，可能会失败。对于缓存模式，Driver 检查已记录的 ptxas 命令行。 没有该记录，Driver 查询返回 `CUDA_ERROR_NOT_SUPPORTED` 并保存其输出。 Runtime 报告在该情况下SDK 默认为 0 默认为 `cacheModeCA`。 在测试的 GA102 中，默认的每个功能共享- 移动允许值是 49,152 字节减去静态共享- 模量要求。

<a id="features-outside-this-scope"></a>
## 此范围以外的特征

开放兼容区域包括原型macOS `nvcc`、其余的NVRTC、其他的CUDA图表节点类型和图管理 APIs、另外的CUDA Driver和Runtime APIs,以及更广泛的cuBLAS和cuDNN的覆盖范围。 此外，cuSPARSE SpMM格式和算法、SpGEMM内存估计和再利用、更广泛的三角求解器覆盖面以及额外的cuSOLVER和PyTorch CUDA操作也仍然开放。以下框架证据确定了经过测试的后端、操作和模型配置。

`VK_NVX_binary_import`登记为Vulkan,但Hhronos没有批准**。NVIDIA的CUBIN保证与NVIDIA生产的二进制相匹配。将结果作为测试过的NVK库、CUBIN、建筑和工作量的具体处理。[Vulkan 扩展引用](https://docs.vulkan.org/refpages/latest/refpages/source/VK_NVX_binary_import.html) - [CUDA 二进制兼容性](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/cuda-platform.html#binary-compatibility)

<a id="evidence-and-how-to-verify"></a>
## 证据和如何核实

Python 源代码 JIT 回归检查 259 混合型结果、两个保镖值以及 RTX 3080. 混合内核与主机引用完全匹配。 26 双精度后结果位数为位。 均 LLVM 和 NVIDIA libNVVM 12.9.86 和紧紧的 libdevice 通过 259 通过 ++ 双精度正弦值 DBL_MAX 带有最大绝对错误 1.11e−16 和完整的保护值。 NVIDIA 编译器使用可选的离线大角缩放 3.1 造物主和造物主从这叉子上造出来。 SDK 读取链接函数从符号特定资源记录中计数的注册数据，并校验直接称为叶函数的堆叠足迹。 NVIDIA 编译器还传递了一个 C 客户端，该客户端为 `compute_86` ,检查 PTX 全部目标和执行的向量加法 259 使用叉子构造 NVK 制造者，同一个 C 客户端也传递了全部 259 数值，以及使用原始 NVIDIA 没有架构选项的编译器。 PTX 所指定的虚拟 `sm_52` 链接的 cubin 包含物理 `sm_86` 图标。未变的存档 Cubain 过长 1, 64, 65 和 4,099. 3.0.5 和 3.1 NVK 在此测试的二进制拒绝 physical/virtual 组合。 Driver 链接从一个链接镜像中运行两个独立编译的入口，并报告了对错误的诊断 PTX 。 3.1 铸造器和叉建铸造器，第三个内核从一个单独的内核调出一个设备功能 PTX 通过一个 ELF type-58 搬迁，与所有 67 输出和两个保值被校验。 3.0.5 制造者在舱载时拒绝了同样的迁移。

单独的 Numba 0.59.1 模块测试使用真实的设备阵列、预编集模块、清晰流和RTX 3080. 上的补全事件，所有 257 添加内容都与主机引用匹配，所有四个保护字都完好无损。 Driver 读取已装入的 cubin 的函数属性。在运输的矢量内核上，它报告12登记册每条线、380常数字节、零静态共享和本地字节以及最大区块大小的1,024线。对于NVIDIA - 编译正弦条目，SDK报告的44登记册每线、500常数字节、零静态共享字节、40-byte 单轨迹足迹和1,024. NVIDIA nvJitLink的最大块尺寸，独立报告了44登记册、40-byte累积堆栈和468+32常数字节。上溢 Numba 的 1,000-element 本地数测试返回 4,000 和 8,000 本地字节，用于 int32 和 float64. 与 NVIDIA 本地驱动器的精确属性对等。 尚未在这个 cuban 上测量。 从支持的元数据无法确定的资源查询返回错误。

原llama.cpp b12921 CUDA后端初始化器和公开的`ggml_backend_graph_compute`在RTX 3080. SCALE SCALE 和 SCALE SOFT_MAX 上运行了三个两个节点图，分别产生51 FP32结果，最大绝对误差为0和2.98e−8. Fused RMS_NORM MUL 生成16,384 FP32结果，横跨4096四行，具有每列重和Epsilon 1e−6.,其最大绝对误差是1.19e−7. 全部152源单位，这些单位在选定的上游CUDA配置中已编集并链接到一个原x86_64插件。这三张图以强烈的符号分辨率通过，原`llama-bench --list-devices`将RTX 3080列为`CUDA0`。

原件 Q8_1 激活内核 `quantize.cu` 链接成一个单独的 sm_86 镜像，启用 Q4_K 与上游后端的单 token 矩阵向量乘。 256 × 384 和 512 × 384 匹配的案件 CPU 量化和双精度参考点积 3.73e−9 和 8.85e−9 平衡 Q8_1 启动 `GGML_CUDA_PDL=0` 。在相同的形状上， Q8_1 缩放和测试非零组总和给出的最大绝对误差 2.52e−8 和 3.31e−8. 两次测试都使用了 9,437,184 从 Qwen3-8B Q4_K_M GGUF 电压 `blk.0.attn_q.weight` ( 4096 × 4096 最大绝对误差 4096 产出为 1.27e−7 零和组别； 1.55e−7 与全部 128 组数合计非零。

b12921 CUDA 插件和库存 `llama-completion` 运行 Qwen3-8B Q4_K_M 与私有的渲染器， `NVK_CUDA_VA_GUARD_RANGE=0x200000000:0x1000000000` ,并 `GGML_CUDA_PDL=0` 。地址保留妨碍可读性 GGUF 主机映射被误认为重叠 Vulkan 缓冲设备地址。 `-ngl 12` , llama.cpp 指定输出层和 11 下使用日刊 36 变压器块到 CUDA0 拨款 1719.57 米布公司 GPU 模型权重，并复制 CPU 6个贪婪的象征 ` Paris. The capital of Germany` 这些检查使用了快速 `The capital of France is` ,上下文 256, 批次和微批次 1, 和四个 CPU 线程

36Transformer 层和CUDA0(`-ngl 37`)的输出层都与CPU 对照相同，GPU持有4455.34 MiB的模型权重和36.00 MiB的KV缓存。CPU保留了333.84 MiB的映射式重量，包括输入嵌入。 Flash Attention被禁用。ggml 主机缓冲类型从选中的物理设备中获得其每个位置的限制。 在这个 RTX 3080 上的限制是 2 GiB, 允许上游规划师在 Shor 边界分割 4,671,766,528-byte 重量缓冲。 与上游来源相比，调整后的翻译单位生成了 byte- unific PTX 和 sm_86 cubin。CPU和CUDA的后端在另一场12-token贪婪的比赛中回答“object:______?” 并接着提出同样的后续问题。

教师强制比较在每个职位上都使用相同的前缀，并对所有职位进行比较。 151,936 登录反对 CPU 后端。 只有输出层在 CUDA0 ( `-ngl 1` )或加一个变压器块( `-ngl 2` 在六号阵地 CPU 选中 ` Germany` ( 21.3372 ) 提前 ` France` ( 21.3164 )所选的单层运行 ` France` 双层运行 ` Italy` 。该位置的词汇表上的绝对平均值差异是 0.1604 和 0.1599 ;所有登录都是有限的。输出重量是 Q6_K 形状 4096 × 151936. 在全部卸载时，所有六个顶级标牌都匹配，每个登录都是有限的。 911,616 得分对，平均绝对差是 0.1473 最大绝对差数是 1.1162. 第六个问题 GPU 德国排名( 21.5137 ) 仅意大利上空( 21.5068 需要分别评价模型的准确性和吞吐量。 [图形和严格链接构建指令](../tests/ggml-graph/README.md)

CUDA Graph启用了一个单独的 b12921 后端结构，运行了与 37/37 层相同的 Qwen3-8B Q4_K_M 模型。 英国和中国的 20-token 贪婪运行与其 CUDA Graph禁用控制字节相匹配。 Runtime API 跟踪测量了三个成功捕获、 三次即时和 69 图形启动，以及三次捕获、 三次即时和 81 中文启动。控制使追踪抓取和重放 APIs 的调用为零。 中国测试也与启用的上方图形优化开关匹配。 这些操作运行了用过的上下文 256, 批次和微批1, 4 CPU 串线，相同的私人制导器、 PDL 禁用和闪光注意功能被禁用。 它们覆盖稳定形状解码。 [复制和追踪来源](../tests/ggml-graph/README.md#verifying-cuda-graph-replay)

记录 RTX 3080 通过运行 Driver API 矢量加长 1, 64, 65, 和 4099 这些长度也随着一个 ELF 从内存中装入的 cubin, 未压缩 NVIDIA 从记忆中装入 cubin fatbin桶，以及 Clang 生成 PTX 从内存装入。 导入 GEMM 测试镜像通过所有四个转换组合；全部 399 元素匹配 CPU 确切的参考，包括初始产出贡献。 Runtime 向量加法通过了相同的四长。 Runtime 加起来 cuBLAS SGEMM 通过 9 N/T/C 换配配对换配点换垫零 K/zero-beta 和最后检查。 `cublasGemmEx` 通过 FP32 , FP16 ,并 BF16 input/output 将支持的转接案件组合在一起，四舍五入产出和保护值。 CUDA - 标头测试；地址 overflow/final-range 校验和校对输出批次在写前被拒绝。 cuDNN 9 前端子集传递三个数字引用案例 negative/error 检查。 使用后向数据和后向过滤 `ALGO_1` 每个经过两个 CPU - 参考显示最大绝对错误的形状 0, 也与公务人员 cuDNN 9.28.1 头文件；例数包括 batch/grouping ,过滤器翻转，乙- 零，带有 NAN 初始输出、 步进、 挂接和放大。 直接启动 FP32 1x1 训练检查是否适合y= 3x 从初始重量为零，学习率为 0.05. GPU 执行变速和重量更新。主机计算损失和输出梯度。 45 页：1 0.0439453125 步进 5, 然后， 2.84217e-13 步进 24. 一步步来 25 体重是准确的 3 四个预测都与目标完全吻合 65-element 检查。

公众 `cudnnSoftmaxForward` 和 `cudnnSoftmaxBackward` 电话打在 RTX 3080 下使用 FAST , ACCURATE ,并 LOG 两者 INSTANCE 和 CHANNEL 削减。 CPU 参考使用双精度，最后结果取舍到 FP32 数字中最大的绝对差别是： 1.20e−7 (四舍五入) 273-element INSTANCE 减幅最多 7.46e−9 测试覆盖 NCHW ,卡通和加插 NHWC 外观、前向输出和梯度等别名， alpha/beta 蓄积，一个NAN填充的目的地，零beta，事件顺序流，在更换被摧毁的流后处理再利用。 FP16 和 BF16 rank-4 检查还通过了所有三种算法和两种组合模式，它们都具有独立的四面形、确切的别名、NAN β-零处理和连接到均衡的存储转换。

后端 C 操作绘图测试已根据官方文件编译 cuDNN 9.28.1.4 标题和运行 RTX 3080. 它提供变幻，偏向 ADD ,并 ReLU 不适用扶养令的描述并经过核实 90 输出值相对于 a CPU 通过 Huristic A 和明确引擎索引引用 0. 独立的后向数据( 32 和后向过滤器( 54 图表也匹配 CPU 引用。 Matmul 检查覆盖的级别 2 独立( 4 输出；排行 3 分批广播 transposed/pitched 输入和投影输出( 8 ; 级别 3 间断输出批次 (% 1) 12 ; 和级别 4 以偏差和 ReLU ( 24 输出， 11 负测试拒绝形状和计算类型不匹配，非零铺设，尺寸过小， A/C 在撰写前，正在别名、 溢出、 离线指针和对调输出批次。 测试还覆盖虚拟中间体、 工作区、 被打乱的外部 UIDs , 保护值，无效 UIDs ,并且没有部分写到验证失败。 NVIDIA cuDNN 前端 v1.33.0 客户运行 convolution+bias+ ReLU ( 24 和分批的 matmul+bias+ ReLU ( 18 输出， 9 平板输出与其独立输出匹配 CPU 引用，最大绝对错误 0 使用 512 工作区字节。 cuBLAS `GemmEx` 混合储存和 cuDNN 数学 FP32 使用共享的 macuda 计算 GEMM 库宾；他们的 CPU - 推荐调查是独立的，不是直接的交叉 API 比较。

粘糊糊的不同步 Driver API 测试通过 HtoD、 DtoD、 DtoH、 字节间距、 事件顺序 4,194,304 值，以及使用 RTX 3080. 对照官方文件汇编的测试 NVIDIA CUDA 12.9 头文件也经过 Runtime 固定传输和存储 65,539 字节。 Runtime 回归套件通过钉住和可打印的传输、流序排序、范围与重叠错误，并用队列工作释放被钉住的内存。 push/pop , GetDevice ,设备 UUID , duplicate/destroy 处理，上下文 ID 检查通过。 `cudaMemGetInfo` 返回现场 free/total 内存 RTX 3080 Vulkan 大量预算可见 DtoH 在返回前完成 cuFFT 通过硬件套件 FP32 C2C, R2C, 和 C2R 单行长、分行数、就地和就地布局，以及防守 CPU 参考文献。 511-point 直接 DFT 通过了与短变相同的耐受度。 65,536-point 转动脉冲，未经正常化的最大绝对组件错误是 0.001185 (预期峰值 65,536 重新创建 CUDA 上下文产生新的上下文ID, 无效 FFT 该套房还建造和通过与官方 CUDA 12.9 Runtime 和 cuFFT 11.4.1.4 头

一样 GPU 中，两个直流传递到一个保护的矢量依赖性和一个 cuBLAS - 来... cuDNN 依赖性。 压力运行队列 48 过自有内核 1,048,576 元素并返回 `CUDA_ERROR_NOT_READY` 全部 48 即时完成查询。 同步后，每个输出等于 CPU 参考文献。 Runtime 和 Driver stream/event 编译时也通过探测器 NVIDIA CUDA 12.9 头文件。 这些检查测量了不同步的提交，并排列一个队列。 [API流流](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__STREAM.html) · [事件API](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EVENT.html)

```sh
make -C cuda
make -C cuda probe
make -C cuda test
NVK_CUDA_NVJITLINK=/path/to/libnvJitLink.so.12 make -C cuda test-ptx
```

测试目标需要安装 NVK ICD ,一个支持的 NVIDIA GPU ,并登入 `sm_86` 可选核心重建道路，其来源记录在 [`kernels/`](../kernels/README.md) 6. 更广泛的支持性债权应列出 API /工具箱目标，包括每个索赔的硬件测试 API ,数据类型、启动表格和库程序。 PyTorch CUDA 只有在 CUDA - 有根据的构建报告 `torch.cuda.is_available()` 和通过 GPU 操作员检查，没有后退。 [CUDA 组件矩阵](https://docs.nvidia.com/cuda/archive/13.1.2/cuda-toolkit-release-notes/index.html#cuda-toolkit-major-components) · [PyTorch 安装矩阵](https://pytorch.org/get-started/locally/)
