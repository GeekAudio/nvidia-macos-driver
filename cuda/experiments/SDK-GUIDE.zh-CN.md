<a id="nvk-backed-cuda-compatibility-sdk-for-intel-macos"></a>
# Intel macOS 的 NVK CUDA SDK 历史指南

[English](SDK-GUIDE.md)

存档开发参考。 范围请见 [实验索引](README.md)。

该项目将LLM级本地推理列为优先事项，包括GPU卸载、正确性和推理通过量，见[推理释放指南](../inference/README.md)和[支持的配置](../INFERENCE-COMPATIBILITY.md),训练和微调不在发布支持范围范围之内，其来源和测试仍然是实验性的。

这个实验 SDK 允许本地 x86-64 macOS 程序调用一个 CUDA - 兼容的 C API , 并在安装的 NVK 驱动器上运行兼容的 NVIDIA `sm_86` cubins。 它用苹果 Clang 建立主机库。 它不是 NVIDIA CUDA 工具包，头文件中的 API 符号并不意味着支持完整 CUDA API。

API范围、硬件证据和现行验证限额见[COMPATIBILITY 时间](SDK-API-VALIDATION.md)。

测试镜像盖 CUDA 图节点除去和可执行儿童替换，实数和复数的Cholesky,以及 PyTorch CUDA 汇编和 cuDNN 发现 cuDNN 9.28.1 兼容库涵盖选定的遗留和后端 C 操作。 PyTorch 2.8 Python 扩展初始化 RTX 3080 执行 CUDA 矢量算术、 元素自动分析、 跨流事件测试、 图回放、 经典 cuBLAS 选择了两个主机线索的矩阵产品和梯度，实数和复数的 LU 解决方案和梯度 SVD 路径和 FP32 cuDNN 进化训练。 使用兼容矩阵检查框架覆盖范围。

<a id="requirements"></a>
## 所需经费

- 英特尔 x86-64 macOS 带有 Xcode 命令行工具。
- HighDelay/GeekAudio NVK驱动器和兼容的NVIDIA GPU。 RTX 3080/GA102 `sm_86`是测试配置。
- Khronos Vulkan - 头，默认可在 `~/Vulkan-Headers/include` 处获取。 需要时设置 `VULKAN_HEADERS` 到另一个取出。
- 对于包含的二进制装置，不需要CUDA工具包。设备镜像是预先建造的，目标为`sm_86`。

SDK 在调用过程中加载其可选的 `renderer/libvulkan_nouveau.dylib`。 没有该文件，SDKs 使用 `/Library/GPUBundles/nvmtl/libvulkan_nouveau.dylib`。 设置 `CUDA_VK_ICD_LIBRARY` 绝对的 dilib 路径以覆盖任意选择。 Vulkan 执行必须暴露 NVIDIA 设备、 缓冲设备地址和 `VK_NVX_binary_import`。

CUDA 模块- 全球地址和符号副本需要 NVK 模块- 全球桥。 [制造者补丁](../renderer/nvk-module-globals.patch) 适用于 `ba557f12bf1d53748a5167f1bdc46b970c906e74` 上的 HighDelay / nvidia- macos- driver- nvk。 从驱动器检查中构建它，然后在运行 [设备- 全球回归](../tests/device_globals/README.md) 时选择生成器。

同一个转换器对 SM86 CUDA 通用共享本地地址窗口进行初始化。 运行 `make -C cuda test-generic-address-spaces` , 使用选中的转换器来校验跨行共享内存，一个本地指针通过一个设备函数。

<a id="build-and-run"></a>
## 构建和运行

```sh
make -C cuda
make -C cuda probe
make -C cuda test
```

构建目录默认为 `cuda/build`; 以 `OUT=...` 覆盖它。 `probe` 报告了检测到的设备。 `test` 运行矢量、 GEMM、 Runtime 启动配置、 函数资源、 cuBLAS / cuBLASLt、 cuDNN、 无音波- 模里、 cuFFT、 cuSOLVER、 cubin/fatbin/PTX-loading 和 Clang 主机启动检查，并要求 NVK 驱动器和 GPU。cuBLAS、cuBLASLt、cuDNN、cuFFT和cuSOLVER库在默认情况下发现它们与SDK相比的捆绑式CUBIN装置。 当将镜像储存到别处时，这些路径被`NVK_CUDA_GEMM_CUBIN`、`NVK_CUBLASLT_GEMM_CUBIN`、`NVK_CUDNN_CUBIN`、`NVK_CUFFT_CUBIN`、`NVK_CUSOLVER_CUBIN`(Cholesky)或`NVK_CUSOLVER_LU_CUBIN`所覆盖。

<a id="api-coverage"></a>
## API覆盖率

CUPTI启动活动可通过`libcupti_nvk.dylib`和`libcupti.dylib`别名获得。 SDK 船舶本地活动标题。运行 `make -C cuda test-cupti-activity-gpu` 以检查 Runtime、 Driver 和 Kernel9 与选定 NVK 铸造者的相关性。 [支助CUPTI活动](SDK-API-VALIDATION.md#cupti-launch-activities)

| 库 | 支持子集 |
| --- | --- |
| `libcuda_nvk.dylib` | 设备查询和 UUID, 一个重计的主上下文，一次加一个清晰的上下文，一个当前文本堆叠、 设备及固定主机配置，同步和无同步的复制件，byte memset, PTX /cubin 连接，module/function 查看，以及默认流或清晰流的内核启动。 见 [`cuda_subset.h`](../cuda_subset.h)。 |
| `libcudart_nvk.dylib` | 基本设备、 设备、 定点主机配置、 同步和不同步的复制、 介质、 同步、 APIs 错误、 `cudaLaunchKernelExC` 错误、 `cudaFuncGetAttributes` 和 Clang 生成的已注册的预建库的启动根根。 包括 CUDA 12.9 `cudaDeviceProp` v2 ABI、 选定设备属性、 指针分类、 `VK_EXT_memory_budget` 可用时预算支持的 `cudaMemGetInfo` , 以及 CUDA 图流捕捉和重播。 |
| `libnvrtc_nvk.dylib` | macOS客户端可以用 NVIDIA NVRTC 编译 CUDA C++, 查询其支持的架构，并检索 PTX、 CUBIN、 LTO IR 设备、 日志和降低模板名称。 |
| `libnvJitLink_nvk.dylib` | macOS 客户端可以将单独编译的 GPU 代码与 NVIDIA 12.9 设备链接器连接。 公共库及其工作人员在用户空间运行。 |
| `libnvvm_nvk.dylib` | 公共 NVVM 程序、 模块、 校验、 编译、 结果和诊断 APIs。 默认工人使用Darwin LLVM NVPTX。 设置 `NVK_CUDA_LIBNVVM` 选择 NVIDIA 的 Linux x86-64 编译器。 |
| `libcublas_nvk.dylib` | `cublasSgemm_v2`、`cublasGemmEx`、`cublasSgemmStridedBatched`和`cublasGemmStridedBatchedEx`使用共享的GEMM内核。 `GemmEx`支持FP32、FP16和BF16输入存储，同时使用`CUBLAS_COMPUTE_32F`和有限的output/algorithm组合。 `cublasStrsmBatched`支持FP32 left/right三角解答、upper/lower矩阵、N/T/C操作、unit/non-unit对角、设备-居住点阵列和处理流。 |
| `libcublasLt_nvk.dylib` | 16 cuBLASLt 控件、矩阵布局、马图 descriptors/preferences、一个超值结果和 `cublasLtMatmul` 的入口。 GEMM 路径支持 FP32、 FP16 和 BF16 矩阵，并使用 FP32 计算、 row/column-major 版式、 转换和标注 batches/broadcast. |
| `libcudnn_nvk.dylib` | cuDNN 9 遗留的C子集，加上FP32批次(前向和后向)正常化推断和训练的有限后端C操作图路径，变迁、交配和逐点ADD、MUL和ReLU。革命支持 rank-4 和 rank-5 FP32 / FP16 / BF16 数据，并有独立的正面进步，并包装了 OIHW / OHWI 或 OIDHW / ODHWI 过滤器；战斗队支持 2 - 4 级，且不重叠 padded/transposed 矩阵进步和广播批量轴。 前革命支持两种模式、 步态、 对称地划、 放大、 alpha/beta 和隐含- GEMM 组，零相容工作区。后向数据和后向过滤器使用 `ALGO_1`。 遗留的 FP32 批次正常化支持推断、 训练和后向。 遗留的 FP32 激活和 2D 集合支持前向和反向移动 rank-4 调用。 遗留的 FP32 Softmax以 INSTANCE 和 CHANNEL 模式以 FAST、 ACCURATE 和 LOG 支持前向和向后。 图表计划支持虚拟中间体、 engine/heuristic 选择、 工作区和变体组合。 |
| `libcufft_nvk.dylib` | FP32和FP64 rank-1和rank-2变换、单设备Xt计划和执行、调用员分配的工作区和流选择。 Rank-1支持四轮曲式的批次。 Rank-2和rank-3支持包装或拼装的复杂变换，并在FP32和FP64中包装真正的变换。 Rank-3实际计划还支持加插行的就地执行。见[工作区测试](../tests/fft_xt_workarea.c)和[兼容性矩阵](SDK-API-VALIDATION.md)。 |
| `libcusolver_nvk.dylib` | 用于打字、 X 和折旧的通用 APIs 的 Real FP32 / FP64 密密库尔斯基和 LU。 LU 支持以可选的 1-based 支流和方解法进行矩形因子化，包括多右侧和 N/T/C 操作。 GPU 测试是 `bin/cusolver_cholesky` 和 `bin/cusolver_lu`。 |
| `libcusparse_nvk.dylib` | 通用的 FP32 / FP64 CSR 和 CSC SpMV 和斜纹- 批次 SpMM、 矩阵和矢量描述符、 host/device 弧和 CUDA 流选择。 运行 `bin/cusparse_spmv` 和 `bin/cusparse_spmm` 以检查硬件路径。 |

CUDA Driver 和 Runtime 调用多个主机线，共享一个主上下文。 每个主机线的当前文本堆叠可以按下主上下文和一个明确的上下文。 流、 事件和上下文同步等待提交 GPU 的工作，而其他主机线索可以发布 Driver 调用。 经典 cuBLAS 允许多个主机线使用一个控件，而 CUDA 的上下文则在每条线索上出现。`cuDeviceGetUuid`报告设备 UUID。 Runtime lazily 保留和设置设备主上下文，通常保留其进程寿命的参考值；`cuCtxSetCurrent(NULL)` 后再使用控柄，如果外部释放使其失效，则重新获取控柄；`cuDevicePrimaryCtxRelease_v2` 释放主要环境；`cuCtxDestroy_v2` 摧毁明确环境。 最后一次释放留下当前环境，直到被清除或关闭为止。Driver 和 Runtime 入口解答者选择 `cuStreamGetCtx` 两个参数用于CUDA API要求的 12.5 和 12.5 前三个参数 `cuStreamGetCtx_v2` ; 绿色环境没有执行。 `cudaMemGetInfo` 查询实况 Vulkan 堆积预算以及通过 `VK_EXT_memory_budget` 使用；只有当 Vulkan 设备暴露了该扩展范围时才可用。内核、 设备副本和字节填充的清晰流向 Vulkan 计算队列中的单列提交。 Pinned- host 传输使用一致的主机配置，并且可以以同步方式完成。 可选 HtoD 使用后端自有的列队，而可调用 DtoH 在调用返回前完成。 GPU 围栏的串列和事件查询报告完成。 Pinned- host 配置只支持有文件的 Runtime 和 Driver 旗帜。cuBLAS, cuDNN, cuFFT, 和 cuSOLVER 支持流选择。 共享的队列将设备执行序列化。 CUDA Graph支持流捕、 基于事件的叉子和连接、 事件记录和等待节点、 即时化、 兼容的可执行更新和不同步重播。 cuDNN OperationGraph 描述 cuDNN 执行计划的慢速操作和依赖性。 `include/` 下的头文件描述这些子集。它们不是完整的 NVIDIA SDK 头文件；没有支持的 API 电话、 数据类型、 布局、 算法和流模式不属于执行范围。 可用的演进程序可以参与一个狭窄的训练循环，但不能提供完整的 cuDNN 训练生态系统。兼容性矩阵跟踪API在cuBLAS、cuDNN、cuSPARSE、cuSOLVER和NVRTC以及CUDA-启用PyTorch中的覆盖范围。

遗产和版本 `cuDevicePrimaryCtxReset` 入口清除了主要环境的资源并保存了调用方的 Driver 保留参考文献供发布。 `cudaDeviceReset` 和 `cudaThreadExit` 重新初始化 Runtime 保留按需求排列的活流池分配。 Driver 上下文为当前， Runtime 重置其内部启动状态并保持 Driver 可用资源。 [重置测试和范围](SDK-API-VALIDATION.md#device-reset-and-context-lifetimes) .

CUDA 12.9 每行默认流电话使用所选的流，用于线性存储和投放内存副本、字节填充和内核发布。见 [移交完成规则和测试](SDK-API-VALIDATION.md#per-thread-default-stream-memory-and-launches)。

Driver 和 Runtime 时间段电话读取共享 NVK 队列上记录的 GPU 时间戳。 原始和 CUDA 12.8 版本的入口返回毫秒。 事件创建支持屏蔽同步和禁用时间。 见 [时间测试和限制](SDK-API-VALIDATION.md#cuda-event-timing)。

<a id="compile-cuda-c-at-runtime"></a>
### 运行时编译 CUDA C++

在提取的 SDK 中运行 `bin/cache-nvrtc` 以缓存 NVIDIA NVRTC 12.9.86 及其匹配内建物。 使用 `bin/cache-nvrtc --wheel /path/to/wheel.whl` 进行离线安装。 助手检查方向盘和提取的文件，以锁定 SHA - 256 摘要。 SDK 将一个 Mach-O `libnvrtc.dylib` 和一个 x86-64 工人装船。 每个编译器都从用户缓存中装入原始编译器。可以在 `NVK_CUDA_LIBNVRTC` 和 `NVK_CUDA_NVRTC_BUILTINS` 中选择带有绝对路径的自定义缓存。

通过源和可选头文件到 `nvrtcCreateProgram`, 然后调用 `nvrtcCompileProgram`。 选项 `--gpu-architecture=sm_86` 生成一个可用 `nvrtcGetCUBINSize` 和 `nvrtcGetCUBIN` 并可用 `cuModuleLoadData` 直接装载的镜像。 PTX 使用 `--gpu-architecture=compute_86`。 Driver 使用外部 nvJitLink 将 PTX装入此 GPU。对于 C++ 模板内核，在编译前登记其表达式，并在装入函数前请求降低名称。

从提取的 SDK 中，使用一个兼容的 nvJitLink 库运行本地客户端。 第二个命令需要 Numba 0.59.1 环境描述如下。

```sh
NVK_CUDA_NVJITLINK=/path/to/libnvJitLink.so.12 ./bin/nvrtc_compile_run
./bin/numba-cuda-python ./tests/numba_nvrtc.py
```

本地客户端来源为 [NVRTC 实例](../tests/nvrtc_compile_run.c)。 要构建客户端，请添加 SDK 包含目录和 `-L"$SDK/bin" -lnvrtc -lcuda` 的链接，以及一个合适的运行时搜索路径。 引用界面在 [NVIDIA NVRTC 12.9](https://docs.nvidia.com/cuda/archive/12.9.1/nvrtc/index.html) 中记录。

<a id="link-separately-compiled-cuda-device-code"></a>
### 单独链接已编译的 CUDA 设备代码

安装 `bin/cache-nvrtc` 和 `bin/cache-nvjitlink` 两个匹配的编译器组件。 每个人接受 `--verify` 进行本地检查，或者接受 `--wheel FILE` 进行离线安装。 SDK 包括 macOS 库和工人。 缓存助手单独安装原 NVIDIA 12.9.86 x86-64 编译器库。

使用 `-dlto` 和 `--relocatable-device-code=true` 将每个 CUDA C++ 翻译器与 NVRTC 翻译器同步。 用 `nvrtcGetLTOIRSize` 和 `nvrtcGetLTOIR` 读取每个二进制处理器。 创建 nvJitLink 处理器，使用 `-lto` 和 `-arch=sm_86` , 然后将这些处理器添加为 `NVJITLINK_INPUT_LTOIR`。 在 `nvJitLinkComplete` 之后，复制连接的 Cubin 和 `nvJitLinkGetLinkedCubin` 并装入 `cuModuleLoadData`。 本地客户端链接到 `-lnvrtc -lnvJitLink -lcuda`。 [NVIDIA nvJitLink 12.9](https://docs.nvidia.com/cuda/archive/12.9.1/nvjitlink/index.html)

从提取的 SDK 中编译两个示例翻译单位，并将其传送到链接器和 GPU 测试。

```sh
./bin/nvrtc_lto --emit-dir ./nvrtc-lto
./bin/nvjitlink_public --lto-dir ./nvrtc-lto
```

要重复 SAXPY 交叉模块检查，使用 NVIDIA 的未修改的 CUDA 样例 v12.9, 下载定点样本并运行下面的命令。 验证器比较了所有 4,096 值。 [NVIDIA jitLto 来源](https://github.com/NVIDIA/cuda-samples/blob/cab7c66b4fcf35b09ea8fbc4c3c1a9272e92d997/Samples/4_CUDA_Libraries/jitLto/jitLto.cpp)

```sh
python3 tests/verify_jit_lto_sample.py /path/to/jitLto.cpp
```

<a id="driver-entry-point-lookup"></a>
### Driver 入口查询

应用程序可以通过 `cuGetProcAddress`、 `cuGetProcAddress_v2` 或 `cudaGetDriverEntryPointByVersion` 的基名、 API 版本和默认流标请求 Driver 函数。 Driver ABI 的四条参数从 CUDA 11.3. 开始。 五个参数表格在初始化前添加了 CUDA 12.0. 查找工程中的查询状态。 普通环境创建根据请求版本选择 3-, 5- 或 4-argument 函数。SM 的亲和和图形共享环境是没有支持的。 单线流标记会选择匹配的启动、 传输和事件入口。 GPU 工作仍然使用一个命令的计算队列。 从 SDK 运行 `bin/driver_proc_address cuda/kernels/vector_add.sm_86.cubin` 来进行查看和加固内核启动。

<a id="cuda-runtime-launch-configuration-and-function-attributes"></a>
### CUDA Runtime 启动配置和功能属性

`cudaLaunchKernelExC` 在普通的 Runtime 流路径中启动已注册的内核。 它接受一个没有属性或 `cudaLaunchAttributeIgnore` 的配置。 已知的 CUDA 启动属性在无操作值返回 `cudaErrorNotSupported`; 未知的 IDs 和错误的配置返回错误。 集集启动、 程序独立的启动和 CUDA 图表启动没有执行。

`cuFuncGetAttribute` 读取由装入的 CUBIN 元数据和设备限制建立的值。 这包括资源字段和镜像字段，如登记册、 shared/local/constant 字节、 PTX / 二进制版本，以及当资源扫描能够证明它们时的最大线索。 当单个值未建立时，它返回 `CUDA_ERROR_NOT_SUPPORTED`。 Runtime `cudaFuncGetAttributes` 集合多个字段，因此当无法使用所需的字段时它可能失败。对于没有被记录的 ptxas 选项的 cuban, 单个缓存模式查询返回 `CUDA_ERROR_NOT_SUPPORTED` 和 Runtime 字段 `cacheModeCA` 使用 SDK 默认的 0.

<a id="cublaslt"></a>
### cuBLASLt

出口的cuBLASLt API有16入境点：`cublasLtCreate`、`cublasLtDestroy`;`cublasLtMatrixLayoutCreate`、`cublasLtMatrixLayoutDestroy`、`cublasLtMatrixLayoutSetAttribute`、`cublasLtMatrixLayoutGetAttribute`;`cublasLtMatmulDescCreate`、`cublasLtMatmulDescDestroy`、`cublasLtMatmulDescSetAttribute`、`cublasLtMatmulDescGetAttribute`;`cublasLtMatmulPreferenceCreate`、`cublasLtMatmulPreferenceDestroy`、`cublasLtMatmulPreferenceSetAttribute`、`cublasLtMatmulPreferenceGetAttribute`;`cublasLtMatmulAlgoGetHeuristic`和`cublasLtMatmul`。

已经执行的 GEMM 要求 A 和 B 共享 FP32、 FP16 或 BF16 型。 C 和 D 必须共享一个匹配 A/B 或 FP32 型的输出类型。 它在 FP32 中积累，并使用 FP32 主机 alpha/beta 型标。 矩阵布局支持行主矩阵或列主矩阵、 引线尺寸和批次 ;A 或 B 可以从一个批次中广播，零批次可播放。 输出批次不得重叠。 C 和 D 只能用相同的版式描述符；缺少 C 描述符默认为 D。 操作支持 N/T/C 转换真实数据模式、 默认上下文、 主机指针模式以及一种零工作区的超值选择算法。复杂数据、 其他 compute/scale 类型、 其他前言、 设备指针模式、 指针- array/planar 批次、 额外超值算法和不支持的偏好模式都不属于此子集。 捆绑的 `sm_86` 镜像可以用 `NVK_CUBLASLT_GEMM_CUBIN` 取代。

<a id="cudnn-softmax"></a>
### cuDNN Softmax

使用 `cudnnSoftmaxForward` 和 `cudnnSoftmaxBackward` 的 rank-4 FP32 描述符。 CHANNEL 将每个空间位置的频道正常化。 INSTANCE 将每个批量项目的所有频道和空间位置正常化。 RTX 3080 测试覆盖 NCHW、 NHWC 和 pad NHWC 长步、 前方位置( `x == y` )、 原位梯度( `dy == dx` ) 和流间事件排序。 向后需要 `y` 和 `dy` 的匹配步伐。FAST 和 ACCURATE 目前共享一个最大减号执行。 从提取的 SDK 运行 `bin/cudnn_softmax` 来比较 GPU 结果和 CPU 引用。 设置 `NVK_CUDNN_SOFTMAX_CUBIN` 只选择不同的内核镜像。

<a id="cudnn-activation"></a>
### cuDNN 启动

遗留 BatchNorm 推理和训练支持 rank-4、rank-5 数据张量。推理支持 FP32 数据配 FP32 参数、FP16 数据配 FP32 参数，以及 BF16 数据配 BF16 参数。训练使用设备端批量归约。Spatial 模式按通道分组，Per-activation 模式按通道和空间坐标分组。`cudnnDeriveBNTensorDescriptor` 提供参数形状。训练路径支持可选运行均值和样本方差、可选保存统计量，以及输入和参数梯度的独立混合系数。BatchNorm Ex 接口支持 `CUDNN_BATCHNORM_OPS_BN`，使用零工作区和零保留空间并复用训练内核。`bin/cudnn_batchnorm` 测试覆盖带填充的 rank-4 张量、别名、CPU 有限差分和流间同步。`bin/cudnn_batchnorm_rank5_gpu` 测试覆盖 NCDHW 的 FP32、FP16、BF16 前向、反向和 Ex 调用。[批量归一化覆盖率](SDK-API-VALIDATION.md#cudnn-api-coverage)

`cudnnActivationForward` 和 `cudnnActivationBackward` 支持正步幅 rank-4 和 rank-5 张量的 FP32、FP16、BF16 sigmoid、tanh、ReLU、Clipped ReLU、ELU 和 Swish，并使用 FP32 计算。Clipped ReLU 使用描述符上限，ELU 使用 alpha，Swish beta 默认值为 1。两个接口支持 alpha/beta 累积，以及匹配布局的原地前向或 dy/dx 反向调用。独立 IDENTITY 不支持。`bin/cudnn_activation` 检查 rank-4 混合 NCHW/NHWC 步幅，`bin/cudnn_activation_rank5_gpu` 检查 NCDHW 的六种模式与三种存储类型，共 18 个前向和反向组合。`NVK_CUDNN_ACTIVATION_CUBIN` 可覆盖内置 sm_86 镜像。

### cuDNN Tensor Transform

`cudnnTransformTensor` 支持 rank-4 和 rank-5 的 FP32、FP16、BF16 张量，接受独立正步幅与 alpha/beta 缩放。四维调用使用原有 80-byte ABI，五维调用使用 96-byte ABI 并保持源数据不变。`bin/cudnn_transform_tensor` 和 `bin/cudnn_transform_tensor_rank5_gpu` 覆盖填充布局、存储保护区和 beta 为零的写入行为。`NVK_CUDNN_TRANSFORM_TENSOR_CUBIN` 可覆盖内置 sm_86 镜像。

`cudnnTransformTensorEx` 增加 rank-4 和 rank-5 的零填充与裁剪路径，要求 alpha=1、beta=0，同时保留复用 Tensor Transform alpha/beta 路径的 rank-5 无填充调用。rank-5 支持带独立正步幅的 FP32、FP16 和 BF16 D/H/W folding 与 unfolding。`bin/cudnn_transform_tensor_ex` 回归测试覆盖两种 rank、独立步幅、带保护区的混合填充/裁剪和三种存储格式的 rank-5 D/H/W folding 与 unfolding，并在写入前拒绝无效调用。

遗留 `cudnnScaleTensor` 还可以通过低精度 pointwise 路径原地缩放 FP16 和 BF16 张量。`cudnnSetTensor` 通过 pointwise 主机标量内核，用 FP32 主机标量填充带独立步幅的 FP16 和 BF16 张量。Tensor Utilities 回归测试覆盖两种低精度格式，并检查步幅空隙和保护区保持不变。

<a id="cudnn-2d-pooling"></a>
### cuDNN 2D 池塘

对于 rank-4 FP32 张量，`cudnnPoolingForward` 和 `cudnnPoolingBackward` 支持最大、 最大确定性和平均粘合，包括或排除于底盘中。 SDK 处理正张量长、 粘贴、 重叠窗口和 alpha/beta 缩放。 `bin/cudnn_pooling` 包件测试将结果与 CPU 参考和检查事件排序和守护进行比较。 使用 `NVK_CUDNN_POOLING_CUBIN` 覆盖内核镜像。

<a id="legacy-convolution-algorithm-queries"></a>
### 遗留式算法查询

v7 前向和后向算法查询返回一个决定因素 FMA 每个方向的候选人，无工作区。它们覆盖已执行 2D 和 3D 遗留的卷土重来路径。 FindEx 可用候选人的时间 GPU 活动并等待基准完成。 FindEx 翻转了来电者提供的目的地 `cudnnConvolutionBackwardBias` 减少每个通道的梯度 FP32 , FP16 和 BF16 数组并支持流捕捉。 `bin/cudnn_graph` 测试这些调用与后端示例所用的描述符相同。

<a id="cudnn-backend-c-operation-graphs"></a>
### cuDNN 后端 C 操作图

后端 C 子集将操作描述符编译为 UID - 链接的依赖性图形，因此调用方可以提供执行命令以外的操作。 支持的节点包括 FP32 / FP16 / BF16 convolution forward/backward-data/backward-filter, FP32 matmul, 批次正常化推理和训练( 前向和后向) , 以及逐点 ADD / MUL / ReLU。革命使用 rank-4 和 rank-5 数据，并有正不重叠的长步，包装 OIHW / OHWI 或 OIDHW / ODHWI 过滤器，FP32 累积，独立的 pre/post 粘贴和从形状推断的组。 后端 API 可以写入 FP16 或 BF16 源的 FP32 输出或梯度。Matmul 接受 2 - 4 FP32 级的 1010、 行或列主轴最后两轴布局，并有积极的进步和可选的音轨，并在主轴上进行批量广播。 实际的 shor 元素跨度和指针范围被检查；拒绝重复输出布局、 不支持的形状、别名和距离外的形状。ADD / MUL / ReLU 通过rank-5 支持 rank-3 产出，不重叠的步进、广播投入和独立申报 FP32、FP16 或 BF16 储存。 Houristic A 和 INSTANT 返回一个已安装的引擎配置(全球指数 0 )。计划报告工作区大小和计算虚拟中间体 UIDs ; 工作区保持对齐的虚拟加速器存储，而需要额外抓痕的操作则不被接受。变量包将外部UIDs地图用于虚拟 UIDs 设备指针和提供工作区。不支持动态形状和只运行的中间计划。

<a id="cudnn-layernorm-and-rmsnorm"></a>
### cuDNN LayerNorm和RMSNorm

后端 C 图 API 支持 LayerNorm 和 RMSNorm 前方的推理和训练。 内核使用 FP32 算术并接受 FP32、 FP16 和 BF16 数据。 训练可以返回 FP32 统计数据。 每个操作都在 cuDNN 处理流上运行，并可以被捕获到 CUDA 图表中。 后向使用所保存的统计数据来计算输入梯度和可选折叠梯度。前向和后向节点可以在一个操作图中共享虚拟统计数据。

使用 `make -C cuda test-cudnn-norm` 或 SDK 的 `bin/cudnn_norm` 来运行后端检查。 SDK 默认会装入捆绑的规范 cubin。 `NVK_CUDNN_NORM_FORWARD_CUBIN` 覆盖镜像路径。 使用 `make -C cuda test-cudnn-norm-backward` 或 `bin/cudnn_norm_backward` 来进行渐变检查。 其镜像覆盖为 `NVK_CUDNN_NORM_BACKWARD_CUBIN`。 [普通化图支持](SDK-API-VALIDATION.md#cudnn-layernorm-and-rmsnorm-forward)

<a id="cudnn-scaled-dot-product-attention"></a>
### cuDNN 缩放的点积关注

统一的 SDPA 前方操作使用 FP32 累积值，包括 FP32、 FP16 或 BF16 阵列存储量。 它支持密集和分组的阵列注意、 可选的垫线设备序列长度、 左上角和右下角因果或滑动窗口遮罩、 主机或设备焦距以及 FP32 软式数据。 后端后端描述符消耗了已保存的 O 和自然log LSE 来生成 dQ、 dK 和 dV。输入和梯度使用句柄流支持 CUDA Graph捕获。

在后端测试中使用 `make -C cuda test-cudnn-sdpa` 或 SDK 的 `bin/cudnn_sdpa`。 在 NVIDIA 前端前端前向和后向测试中，`make -C cuda test-cudnn-sdpa-frontend` 使用下方的标记，包括下面的标记。 [SDPA图覆盖率](SDK-API-VALIDATION.md#cudnn-scaled-dot-product-attention-forward)

<a id="using-the-nvidia-cudnn-c-frontend"></a>
### 使用 NVIDIA cuDNN C++ 前端

[本地 C++ 示例](../tests/cudnn_frontend.cpp)使用NVIDIA cuDNN 前端 v1.33.0 验证和执行 FP32 Convulation+bias + ReLU, FP16 / BF16 2D 和 3D 前向和梯度，以及 FP32 批次的 matmul+bias + ReLU 计划。 它选择了 macOS Runtime 和 cuDNN 库，它们通过前端的动态载荷界面与应用程序连接。CUDA Runtime和cuDNN版本查询确定了参考ABIs(12.9和9.28.1),支持的特征列在[兼容矩阵](SDK-API-VALIDATION.md)中。它也捕捉了混杂精度变异、偏差ADD、广播MUL和ReLU作为四个CUDA图节点，同一客户还练习`Graph::batchnorm_inference`,使用四维FP32数据输入ReLU和独立的五维FP32数据。它还核查`Graph::batchnorm`训练的前期情况、可选的运行统计数据和`Graph::batchnorm_backward`消耗同一计划中节省的统计数据。

为了从此校验中构建示例，请在正式前端、 cuDNN 和 CUDA ** 包括目录。 CUDA 包含目录需要 CUDA Runtime、 CRT、 CCCL 和 NVRTC 头文件。 另添加一个安装在单独目录中的每个组件的 `-isystem` 参数。

```sh
make -C cuda test-cudnn-frontend \
  CUDNN_FRONTEND_CPPFLAGS="-isystem $FRONTEND_INCLUDE -isystem $CUDNN_INCLUDE -isystem $CUDA_INCLUDE"
```

可移动的 SDK 同一例子 `tests/` . 它的 README 包括独立链接命令。示例使用 CUDA Runtime 设备分配和副本，以及 SDK cuDNN 后端 GPU 执行。

<a id="numba-cuda-on-the-rtx-3080"></a>
### Numba CUDA RTX 3080上

[`tests/numba_cuda.py`](../tests/numba_cuda.py) 练习 Numba 0.59.1 设备阵列和 Driver API 模块与已检入的 `sm_86` 向量加法 cubin 一起启动。 从安装了 Numba 0.59.1 和 NumPy 的孤立的 Python 环境运行

```sh
SDK=/path/to/extracted/sdk
NUMBA_CUDA_DRIVER="$SDK/bin/libcuda_nvk.dylib" \
  NUMBA_ENABLE_CUDASIM=0 python tests/numba_cuda.py
```

预编示例检查设备阵列、 传输、 启动和完成，没有编译器。 要编译 Python 内核，请使用 SDK 启动器，配有 Numba 0.59.1, Darwin LLVM 21.1.8, 配有 NVPTX 和 NVIDIA CUDA 12.9.86 libddevice 和 nvJitLink。 启动器提供每个 Python 进程所需的库布局 Numba。

```sh
export NVK_CUDA_PYTHON=/path/to/venv/bin/python
export NVK_CUDA_LLVM_BIN=/path/to/llvm/bin
export NVK_CUDA_LIBDEVICE=/path/to/libdevice.10.bc
export NVK_CUDA_NVJITLINK=/path/to/libnvJitLink.so.12
"$SDK/bin/numba-cuda-python" "$SDK/tests/numba_jit.py" --libdevice --nextafter
```

Numba从 Python 函数中释放 LLVM IR。 SDK ' s Mach-O NVVM 适配器将模块传送到本地 LLVM , 用于连接、验证和 PTX 一代。 NVIDIA nvJitLink 将 PTX 转换为 `sm_86` cubin, 安装的 NVK 驱动程序在 RTX 上执行。混合 float32/int32/float64 示例与所有 259 CPU 参考值相匹配，包括校验异常写作和事件完成情况。 [NVVM API](https://docs.nvidia.com/cuda/archive/12.9.1/libnvvm-api/index.html) / [nvJitLink](https://docs.nvidia.com/cuda/archive/12.9.1/nvjitlink/index.html)

要选择 NVIDIA 原创 CUDA 12.9.86 x86-64 Linux 编译器，设置 `NVK_CUDA_LIBNVVM` 与它绝对的路径。 macOS 工人装载未经修改的库并供应其 C/POSIX 语区 ABI 。汇编选项由供应商汇编者负责。 `compute_86` 输出测试未变 nvJitLink 或 RTX 3080 通过 C 客户端和 Numba . LLVM 在此模式下，工具是可选的。

```sh
export NVK_CUDA_LIBNVVM=/path/to/libnvvm.so
"$SDK/bin/nvvm_vector" --arch compute_86 --expect-target sm_86
"$SDK/bin/numba-cuda-python" "$SDK/tests/numba_jit.py" --libdevice --nextafter
```

两位编译器都通过 26-case 双精度 `libdevice.nextafter` 测试比特，包括签名的零和亚正常输入。 使用 CUDA 12.9.86 libdevice , 两位编译器还通过了 259 双精度正弦值，直至 + DBL_MAX , 且有最大的绝对误差 1.11e−16 和两个完整的保护值。 本地的 LLVM 将大角线嵌入。原NVIDIA编译器发出一个离线设备呼叫，在3.1铸造器和从这个叉子上建造的NVK上进行了测试。

NVIDIA libNVVM 12.9.86 默认值为虚拟 `sm_52`。 nvJitLink 编译了 PTX 到 RTX 3080. 的物理 `sm_86` 指令。 从此叉子上建起的投影器读取 Cubin ELF 头文件上的物理结构。 默认的编译和启动测试通过了 259 的所有值，以及两个保护区。

| 测试 RTX 3080 铸造器 | `nvvm_vector --expect-target sm_52` 的供应商默认目标 | 与 `driver_link --require-external-call` 分离 PTX 设备函数 |
| --- | --- | --- |
| 使用 cubin 建筑和呼叫迁移修补法建造叉子 | 已执行 | 已执行，67 值，两个保护值匹配 |
| NullMoth 3.1 | 模块导入失败。 对该编译器使用 `--arch compute_86` | 已执行，67 值，两个保护值匹配 |
| 在此安装 3.0.5 构建测试 | 模块导入失败。 对该编译器使用 `--arch compute_86` | 模块在迁移 58 时导入失败 |

使用 `bin/` 中的这些命令，外部的 NVIDIA 库已配置如上所示。 叉子构造还运行了不变化的物理 `sm_86` / 虚拟 `sm_52` 库，长度为 1, 64, 65 和 4,099.


<a id="link-a-native-host-program"></a>
## 链接本地主机程序

Driver API 声明使用`cuda_subset.h`, Runtime、 cuBLAS、 cuDNN、 cuFFT、 cuSPARSE 和 cuSOLVER 的匹配头文件使用`include/`。 软件包只将应用程序所用的库链接起来。 软件包构建了版本的 `*_nvk.dylib`10 文件以及常规兼容性符号链接，如 `libcuda.dylib`。

```sh
SDK=/path/to/app/SDK
mkdir -p app/bin
clang -I"$SDK/include" app.c \
  -L"$SDK/bin" -lcudart -lcublasLt -lcublas -lcudnn -lcuda \
  -Wl,-rpath,@executable_path/../SDK/bin -o app/bin/app
```

此运行路径示例假设所提取的 SDK 位于 `app/SDK`, 与应用程序 `bin/` 目录相邻。 应用程序和 SDK 可以作为一个文件夹一起移动：库可以解决与 SDK 的 `bin/` 位置相对的 sibling 依赖性和默认内核测试镜像。 只有在 cubain 位于软件包布局之外时才设置明确的内核环境覆盖。

<a id="build-and-use-gpu-images"></a>
## 构建和使用 GPU 镜像

通常路径是用 `cuModuleLoad` 装入一个可兼容的预建 `sm_86` cubin。 对于普通 CUDA 源，有关 Linux 的 CUDA 工具包可以用 `nvcc -arch=sm_86 --cubin ...` 构建设备代码；与 Clang 分别构建 macOS 主机程序。 已检入的测试镜像和建筑来源记录在 [`kernels/README.md`](../kernels/README.md)、 [`kernels/macuda/README.md`](../kernels/macuda/README.md) 和 [`kernels/cudnn/README.md`](CUDNN-KERNELS.md) 中。

发展可选的Clang路线有文件记载：

- [`kernels/compile-cu-sm86-ptx.sh`](../kernels/compile-cu-sm86-ptx.sh) 脚本使用 Clang/LLVM 构建，并使用 NVPTX 支持来将选定的 `.cu` 设备源编集为 PTX。 它使用 Clang 的 CUDA 内建物；它不提供 CUDA 头文件、 `libdevice`、 主机汇编、 `ptxas` 或一般 CUDA 工具包行为。 一个单独的 `nvJitLink` 12.9 步骤可以将 PTX 转换为 `sm_86` cubin。 Kernel 特定的重新生成指令在 [`kernels/cudnn/README.md`](CUDNN-KERNELS.md) 中。
- `kernels/README.md` 显示如何根据嵌入的 NVIDIA cubin fatbin箱来编集 Clang CUDA 主机专用 `<<< >>>` 根块。 这将编辑主机启动包；它不会编译设备内核。
- [`kernels/build-cu-app.sh`](../kernels/build-cu-app.sh) 将一个 `.cu` 源构建为可执行文件，将其设备代码与 Clang/LLVM 编译，将 Cubain 和 nvJitLink 连接起来，将其包装为 NVIDIA nvFatbin , 并编辑主机启动根。 它要求明确提供 `libnvJitLink.so.12` 和 `libnvfatbin.so.12` ; 这些库和 LLVM 工具链都没有被捆绑。

Driver 从文件或内存装入fatbin桶。 编译器的 v1 主机包装器也使用 Driver 内存装入和 Runtime 注册。 fatbin桶可以包含普通、 raw-LZ4 或 Z标准压缩条目。 装载器更喜欢 `sm_86` cubin, 并可以返回兼容 PTX。 Runtime 注册器拥有所选镜像，并在当前上下文中先加载。

可选 PTX 装入时使用 `libcuda_nvk.dylib` 旁边的 `ptxjit` 辅助器。 设置 `NVK_CUDA_NVJITLINK` 用于兼容的 x86-64 Linux `libnvJitLink.so.12`。 辅助器运行离线，目标 `sm_86` 并限制于 PTX 的 64 MiB、 输出 Cubin 和 60 秒的 256 MiB。 Driver 和 Runtime 库负载和 `cuModuleLoadDataEx` 将调试和线信息选项作为 nvJitLink `-g` 和 `-lineinfo`。对于 PTX 输入，`cuLinkCreate` 接受 `CU_JIT_GENERATE_DEBUG_INFO` 和 `CU_JIT_MAX_REGISTERS`, 以 `-g` 和 `-maxrregcount` 的形式转发。 PTX 模块装载器和 Driver / Runtime 库装载器也接受注册限制。 nvJitLink 应用其特定架构的最低登记允许。 CUDA 12.9 将线程信息作为编译器选项。 原始 cubin 保存其调试记录。 NVK 导入视图跳过针对不可装入的 NVIDIA 行表的迁移。使用 `make -C cuda test-ptx-jit-flags` 以这些选项装入并运行已编译的内核。 `cuModuleLoadDataEx` 也支持诊断日志缓冲和动词记录。 Driver 链接器通过 `cuLinkAddData` 和 `cuLinkAddFile` 接受 PTX 和 cubin 输入。 在用 `cuLinkDestroy` 释放状态前先装入链接镜像。

`cuLibraryLoadData` 和 `cuLibraryLoadFromFile` 接受相同的支持代码格式，而不使用当前上下文。 `CUlibrary` 拥有导入的模块。 `cuLibraryGetKernel` 返回一个库拥有的控件，`cuKernelGetFunction` 将它解析为当前上下文中的函数。 默认加载模式是 `LAZY`。 在使用 Driver 装入 APIs 以将库导入现有和新建的背景之前先设置 `CUDA_MODULE_LOADING=EAGER`。使用 [Driver 库设置](../tests/driver_library.c) 公共模式运行两种模式。

重建可选的 PTX 测试镜像并运行两个装载路径：

```sh
cuda/kernels/compile-cu-sm86-ptx.sh \
  cuda/kernels/vector_add.cu cuda/kernels/vector_add.clang.ptx
NVK_CUDA_NVJITLINK=/path/to/libnvJitLink.so.12 make -C cuda test-ptx
```

<a id="hardware-validation"></a>
## 硬件验证

在Intel x86-64 macOS 26.7.4 和 RTX 3080 (`sm_86`) 中，记录到的Driver API 和 Runtime 向量加法检查通过于 1, 64, 65, 和 4099 元素。Driver API 也通过这些长度，内装了ELF cubin、未压缩的 cubin Fatbin 和 Clang 生成的 PTX。导入的 GEMM 与 CPU 参考值完全吻合，所有四个转接配对都吻合。Runtime加上cuBLAS SGEMM通过了9对N/T/C和bounds/error检查；`cublasGemmEx`通过了FP32、FP16和BF16 input/output结合了保护性产出。cuDNN 9转发了3个CPU参考比较及其negative/error检查，并与官方cuDNN 9.28.1头文件进行了汇编。向后数据和后过滤器`ALGO_1`分别通过了两个形状，而CPU参考值又与官方头文件发生了最大错误0,。这些案例包括batch/grouping、过滤器翻转、带有NAN初始输出的β-零、斜坡、铺垫和放大。1x1 FP32变迁在4个样本中学习 y = 3x。训练损失在25 GPU重更新后每3次都达到零。主机计算了损失和输出梯度。Clang产生的主机启动根通过65元素。

cuDNN 后端 C 路径已根据官方程序编译 cuDNN 9.28.1.4 头文件和通过 RTX 3080 硬件检查：一种摇摆的变速 广播偏差 ADD → ReLU 图表匹配 CPU 参考文献 90 通过超速 A 和清晰的引擎索引输出 0. 独立的后向数据( 32 和后向过滤器( 54 匹配的图表 CPU 引用。 Matmul 检查覆盖的独立级别 2 ( 4 产出),级别 3 与分批广播， transposed/pitched 输入和投影输出 8 产出),级别 3 分批输出 12 产出)和等级 4 之后是偏置， ReLU ( 24 输出， 11 负检查拒绝形状和计算类型错配、非零平面、尺寸过低 input/output 在写前别名、 算术溢出、 无效的指针区域，并校对输出批次。 Guards、 虚拟中间线、 工作区、 洗牌 UIDs ,并且检查了无部分写法的验证。 NVIDIA cuDNN 前端 v1.33.0 客户同时执行 convolution+bias+ ReLU ( 24 和分批的 matmul+bias+ ReLU ( 18 输出， 9 (c) 与独立实体(独立实体)相对应。 FP32 CPU 引用，最大绝对错误 0 使用 512 工作区字节。 cuBLAS `GemmEx` 支持有记录的混合输入存储类型 FP32 累积，和 cuDNN 支持 matmul FP32 仅此；两条路径都重复使用共享的 Macuda GEMM 库宾，这些是分开的 CPU - 参考检查，不是交叉... API 精确度测试。

Runtime头文件宣布 CUDA 12.9 x86-64 `cudaDeviceProp` v2布局( 1032 字节，8-byte对齐); ABI已编译时间 size/offset 声明。 RTX 3080, SM 计数来自 Vulkan `VK_NV_shader_sm_builtins` ( 68 SMs) 和 PCI Bus-ID 查勘 0. 如果 Vulkan SM - 计数属性不可用，Driver 属性不支持，Runtime `multiProcessorCount` 仍为零。与行卫兵一起通过 pitched 分配和 2D 行印检查。 设备通过 Vulkan `VK_EXT_memory_budget` 进行实时 free/total 内存报告；没有扩展的装置上无法使用 `cudaMemGetInfo`。 也进行了上下文 push/pop、 `cuDeviceGetUuid`、 上下文 IDs、 GetDevice、 duplicate/destroy 处理。 CUDA 图重播测试将捆绑的向量加法的 cubin 作为参数。 兼容性矩阵列出了支持的节点和操作。

函数资源探测器检查了 RTX 3080 `sm_86` 测试镜像上的元数据属性。 矢量内核报告 12 登记每线、 380 常数字节、 0 静态 shared/local 字节和 1,024-thread 最大值。 链接的 NVIDIA - 混为正弦的输入报告 44 登记、 500 常数字节、 40-byte 每行堆占用和 1,024-thread 最大值。Numba 的本地阵列探测器报告 4,000 和 8,000 的 int32 和 float64 长度 1,000. 的本地字节。 这些数值是 cubin/backend 证据；尚未为每个镜像或属性确定本地 NVIDIA - 驱动对等值。

llama.cpp b12921 CUDA 为本地端构建后端 x86_64 macOS 与全部 152 翻译单位 sm_86 配置。 `llama-bench` 列举 RTX 3080 改为 `CUDA0` 。与主机适配器 Vulkan 分配限额， `llama-completion` 全部生成文本 37 Qwen3-8B Q4_K_M 硬件检查也覆盖 FP32 SCALE , SOFT_MAX ,引信 RMS_NORM 有重量，有单吨 Q4_K 矩阵矢量乘法。 [构建和测试后端](../tests/ggml-graph/README.md) · [数值结果和模型状态](SDK-API-VALIDATION.md#evidence-and-how-to-verify)

这个无序的模具套房穿过了HtoD D和DtoH `vector_add` 内核、 无法对接的字节填充、 订购、 可调阅的副本、 边框和保护值检查，并在工作排队时解密封记。 ABI 对照 NVIDIA CUDA 12.9 头文件已校验 4,194,304 数值和事件顺序 RTX 3080. cuFFT 套件已过 FP32 C2C, R2C, 和 C2R 反对 CPU 奇数甚至长度的引用、批次、 本地加插真实变换、 流选择、 内部指针和保护值。 A 65,536-point 变动- 免疫素变换通过分析阶段比较，反向错误被绑定。 cuFFT 也是建造和运行 NVIDIA CUDA 12.9 Runtime 和 cuFFT 11.4.1.4 这些检查只覆盖有记录的一维子集。

<a id="package-a-relocatable-sdk"></a>
## 套件可移动 SDK

首先构建，然后将匹配的库、 头文件、 示例、 测试和内核测试镜像包起来

```sh
make -C cuda
cuda/package-sdk.sh --output-dir ./dist
```

用 `--renderer-build-dir <build_nvk.sh-output> --renderer-provenance <validation-report>` 包件测试的制版器。 如果制版器是用一个单独的 Git 检查，请使用 `--renderer-source-dir <driver-checkout>`。 包件员检查已记录的修订版、 源头和硬件测试报告。 提取的 SDK 包括`renderer/` 下的证据。 要将先前测试的 NullMoth 3.1 制版器包含在内，请添加 `--renderer-archive /path/to/nullmoth-nvidia-3.1.tar.gz`。 包件员检查释放档案和提取的库。SDK 仍然使用本地安装的内核驱动程序。 [NullMoth 3.1释放](https://github.com/nullmoth/nvidia-macos-driver/releases/tag/v3.1)

该档案包括非同步模仪和cuFFT测试程序、FP32 FFT cubin和重建源头、`bin/clang_host_vector_add`、`bin/make_nvfatbin`、source/header文件、NVIDIA nvFatbin正式测试镜像、Clang生成的`vector_add.clang.ptx`以及cuDNN演化和Softmaxforward/backward cubins和测试。它还包括可选的`kernels/build-cu-app.sh`工作流程。 SDK不包装 LLVM 或 NVIDIA 共享库。

软件包脚本检查固定的 hashes 和 PTX targets/entries , 然后验证Mach-O 结构、 签名、 异常依赖性、 归档路径以及 SHA - 256 显示。 它不建立 SDK 或运行 GPU 测试。 它的肮脏检查覆盖 SDK 输入路径 ; 当输入被修改时使用 `--allow-dirty` 进行清晰标签的本地快照。提取的SDK使用相对库和内核路径，仍然需要安装的 NVK 驱动器和一个支持的 NVIDIA GPU。

<a id="publish-a-validated-sdk-round"></a>
### 发布已验证的 SDK 回合

从驱动器全面退出，维护者部署工作流程在硬件回归和激活后检查成功后呼叫 `bash cuda/push-validated-sdk.sh "$commit" "$active_sdk"`。 脚本检查了活动软件包身份和校验和，然后使用经认证的 GitHub CLI 将承诺的 CUDA 源和所需依赖关系导出到 `GeekAudio/Hackintosh-cude`。 它需要 `hackintosh-cude` 远程程序并核查`main` 修订结果。 `CUDA-Source-Commit` 拖车记录了经验证的来源。中断的推键可以使用相同的承诺和 SDK 目录重新尝试。

在驱动程序检查中编辑 `cuda/HACKINTOSH-CUDE.md` 以更新公共仓库的 root README。 对于仅使用文档的更新，将子文件作为第三个参数传递给您，同时保留已验证的 SDK 承诺和活动的软件包目录。
