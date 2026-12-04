<a id="pytorch-darwin-cuda-toolchain-probe"></a>
# PyTorch Darwin CUDA 工具链探针

[English](PYTORCH-TOOLCHAIN.md)

历史实验。记录中使用相对路径的命令，从 [原测试目录](../tests/pytorch-toolchain/) 运行的固定相对路径的命令。

此测试用于验证 PyTorch 2.8.0 的 CUDA 编译器集成。

1. `TRY_NATIVE_CMAKE_CUDA=ON` 请求 CMake 4.5.1 启用 CUDA 并使用 LLVM Clang 实际可执行程序和 NVK SDK root。 它不提供 `nvcc` shim 或覆盖 CMake 的编译器身份。 如果配置过后，此分支定义了普通 CUDA - 语言可执行目标，以编译和链接 `.cu` 源。
2. 默认构建从 CMake 自定义命令中引用 SDK 的 `compile-cu-object`。 它将一个上游式 CUDA 内核和Darwin主机根编译为 Mach-O 对象，然后将该对象和 SDK Runtime 链接为可执行文件，链接会检查未定义符号。 可执行文件是 513-element 向量加法 Runtime 冒烟测试。 脚本为另外的 GPU 运行而构建。

<a id="inputs"></a>
## 投入

使用已安装的 NVK CUDA SDK 和 `bin/compile-cu-object` 和 `bin/libcudart_nvk.dylib`, LLVM 21 Clang/ `llc` 及 NVPTX 后端，Xcode macOS SDK, 以及 CUDA 12.9 Runtime, CRT, CCCL, cuRAND 和 NVVM 正式输入，ATen 内核带已经使用。 仅可执行的编译路径使用这些输入的 `CUDA_LIBDEVICE`, `NVJITLINK` 和 `NVFATBIN`。

将这些变量设置为已安装的 SDK, LLVM 21 Clang/ `llc`, Xcode SDK, 并匹配 CUDA 12.9 Runtime / CRT / CCCL / cuRAND / NVVM 输入。 对于头文件变量，请使用官方软件包中的 SDK 头文件。

```sh
export CMAKE_BIN=/path/to/cmake
export CUDA_SDK=/path/to/installed/nvk-cuda-sdk
export CLANG=/path/to/llvm/bin/clang
export LLC=/path/to/llvm/bin/llc
export MACOS_SYSROOT="$(xcrun --sdk macosx --show-sdk-path)"
export CUDA_RUNTIME_INCLUDE=/path/to/official/cuda-runtime/include
export CUDA_CRT_INCLUDE=/path/to/official/cuda-crt/include
export CCCL_INCLUDE=/path/to/official/cccl/include
export CURAND_INCLUDE=/path/to/official/curand/include
export CUDA_LIBDEVICE=/path/to/libdevice.10.bc
export NVJITLINK=/path/to/libnvJitLink.so.12
export NVFATBIN=/path/to/libnvfatbin.so.12
bash ./tests/pytorch-toolchain/run-probe.sh
```

CMake 4.5.1 在 `PATH` 上时可以省略 `CMAKE_BIN`。 脚本将日志写入并生成 Mach-O 文件到一个被忽略的临时目录；设置 `BUILD_OUT` 以选择其它位置。

使用 NVK 渲染器和 GPU , 从生成的 `clang-link` 目录中运行 `cuda_host_link_probe`。 它在将结果与主机引用进行比较之前，在 GPU 上分配、 复制和添加两个矢量。 本地 CUDA 配置日志文档为其余 CMake - 语言门。

<a id="pinned-upstream-discovery-path"></a>
## 上游发现路径

v2.8.0 PyTorch源在`cmake/public/cuda.cmake`中`enable_language(CUDA)`之前调用`find_package(CUDA)`。将`CUDA_TOOLKIT_ROOT_DIR`的检查结果复制到已安装的SDK报告丢失了`CUDA_NVCC_EXECUTABLE`、`CUDA_INCLUDE_DIRS`和`CUDA_CUDART_LIBRARY`。FindCUDA搜索`nvcc`、`device_functions.h`在工具箱`include/`之下，以及一个名为`cudart`的库在`lib`/`lib64`之下。SDK 则披露 `compile-cu-object`, 从单独的 Runtime / CRT / CCCL 目录中取出正式的 CUDA 头文件，以及船舶 `bin/libcudart_nvk.dylib`。 提供官方信息包括 root 和实际 Runtime dilib 使 `CUDA_NVCC_EXECUTABLE` 成为唯一剩下的缺失变量，证实发现模块本身仍然需要缺少可执行的编译器。

在对历史遗迹进行修改后，CMake 4.5.1 仍在搜索 `nvcc` 中包括Clang 在内的所有非 NVIDIA CUDA 编译器 IDs, 并引用它来确定 toolkit/version 根。 这意味着Darwin的整合需要一个真正的 CMake 工具包发现路径，用于这个基于Clang SDK 的 Mach-O Runtime 和 Driver 库，并加上清晰的地图。仅仅将Clang命名为 CMake的 CUDA 编译器，并不能通过这个发现大门。

之后有一个 PyTorch 检查来计算：`cuda.cmake` 将 `CMAKE_CUDA_COMPILER_VERSION` 直接比作 `CUDAToolkit_VERSION`。 真正的 Clang 编译器是不同的版本域( Clang 21.1.8 和 CUDA 12.9) , 因此Darwin的调适必须比对 CUDA 工具包版本 , 而不是将 Clang 的编译器版本作为 CUDA 版本。

<a id="build-and-rtx-3080-result"></a>
## 构建和 RTX 3080 结果

x86_64Darwin上，有LLVMClang 21.1.8, NVPTX `sm_86`, CUDA 12.9头文件和CMake 4.5.1:

- 本地的 `enable_language(CUDA)` 尝试停止于 CMake 工具包查找器：`Could not find nvcc executable in path specified by CUDAToolkit_ROOT`。
- 自定义命令 CMake 目标成功。 `compile-cu-object` 发出一个 Mach-O x86_64 对象和一个 `sm_86` cubin ; 其校验程序匹配一个主机注册为 PTX 项和 cubin 文本部分。
- CMake 主机与 `-undefined,error` 相对于 `libcudart_nvk.dylib` 的可执行链接。 12 CUDA Runtime 从内核物体和主机烟雾的所有进口均由该库出口。
- RTX 3080运行程序装载了候选人SDK Runtime, 并与所有 513 元素匹配。

资料来源：[PyTorch v2.8.0 CUDA安装](https://github.com/pytorch/pytorch/blob/v2.8.0/cmake/public/cuda.cmake)、[CMake 4.5.1 CUDA工具包发现](https://github.com/Kitware/CMake/blob/v4.5.1/Modules/Internal/CMakeCUDAFindToolkit.cmake)、[CMake Clang 编译器版本检测](https://github.com/Kitware/CMake/blob/v4.5.1/Modules/Compiler/Clang-DetermineCompilerInternal.cmake)、[CMake CUDA 编译器选择](https://cmake.org/cmake/help/v4.5/variable/CMAKE_CUDA_COMPILER.html)。

<a id="configure-the-native-pytorch-cuda-targets"></a>
## 配置本地 PyTorch CUDA 目标

使用 CMake 4.5.1 的一次性副本和 PyTorch v2.8.0. Set `CMAKE_MODULE_ROOT` 的递归检查结果到包含 `Modules/` 的 CMake 复制装置中的目录。 `PYTORCH_SOURCE` 是检出，`BUILD_OUT` 是可写入的临时目录。 上面的 CMake 原始检查仍然适用于库存安装。

从打开的 SDK ,应用 CMake 和 PyTorch Darwin CUDA 补丁， CUTLASS 小模块的 libc++ 兼容补丁，并播放正式头文件和 libdevice。 CUTLASS 补丁目标 v2.8.0 启动子模块 `ad7b2f5e84fcfa124cb02b91d5bd26d238c0459e` ; 它使用 `size_t` 对工作区输出引用始终一致，并将代理引用特性移出 `std::is_reference` 。 `--include` 选项。

对于仅针对 Ampere `sm_86` 的 NVK 建筑，也应用 `pytorch-v2.8.0-nvk-sm86-only.patch`, 设置 `TORCH_CUDA_ARCH_LIST=8.6`, 并配置 `-DTORCH_NVK_CUDA_SM86_ONLY=ON`。 这样可以保留 SM89 / SM90 - 仅 CUTLASS 内核的 PyTorch 现有不支持的装置分支。 默认关闭，所以通用 CUDA 和 Hopper 构建了上方每页的建筑标志。在此选择加入构建中，减让路径也保持了最大导线启动，只下调每 SM 提示的最小区块，并迫使 `ReduceOp` 设备- 帮助链内嵌。 这避免了 NVJITLINK PTX 注册上限失败的离线助手功能；普通 CUDA 和 Hopper 构建保留上游提示和内嵌行为。CMake 将这个选入定义传递到 CUDA - 只使用语言翻译单位，所以主机 CXX 编译命令会保留现有的标记。

```sh
probe_dir="$PWD/tests/pytorch-toolchain"
git -C "$CMAKE_MODULE_ROOT" apply "$probe_dir/cmake-4.5.1-darwin-cuda.patch"
git -C "$PYTORCH_SOURCE" apply "$probe_dir/pytorch-v2.8.0-darwin-cuda.patch"
git -C "$PYTORCH_SOURCE/third_party/cutlass" apply \
  "$probe_dir/cutlass-ad7b2f5-darwin-libcxx.patch"
# Apply this only for the sm_86-only PyTorch build described above.
git -C "$PYTORCH_SOURCE" apply "$probe_dir/pytorch-v2.8.0-nvk-sm86-only.patch"
python3 "$probe_dir/stage-toolkit.py" "$BUILD_OUT/toolkit" --sdk "$CUDA_SDK" \
  --libdevice "$CUDA_LIBDEVICE" --include "$CUDA_RUNTIME_INCLUDE" \
  --include "$CUDA_CRT_INCLUDE" --include "$CCCL_INCLUDE" \
  --include "$CURAND_INCLUDE" --include "$CUBLAS_INCLUDE" \
  --include "$CUFFT_INCLUDE" --include "$CUSOLVER_INCLUDE" \
  --include "$CUSPARSE_INCLUDE" --include "$NVRTC_INCLUDE" \
  --include "$CUDNN_INCLUDE"

export NVK_CUDA_COMPILE_OBJECT="$CUDA_SDK/bin/compile-cu-object"
export NVK_CUDA_HOST_CXX="$(xcrun --find clang++)"

"$CMAKE_BIN" -S "$probe_dir" -B "$BUILD_OUT/native-pytorch-probe" -G Ninja \
  -DNVK_DARWIN_CUDA=ON -DCMAKE_CUDA_COMPILER="$CLANG" \
  -DCMAKE_OSX_SYSROOT="$MACOS_SYSROOT" \
  -DCMAKE_USER_MAKE_RULES_OVERRIDE_CUDA="$probe_dir/nvk-clang-cuda-rules.cmake" \
  -DTORCH_NVKCuda_ROOT="$CUDA_SDK" -DTORCH_NVKCuda_CMAKE_DIR="$probe_dir" \
  -DTORCH_NVKCuda_TOOLKIT_ROOT="$BUILD_OUT/toolkit" -DPYTORCH_SOURCE="$PYTORCH_SOURCE"
"$CMAKE_BIN" --build "$BUILD_OUT/native-pytorch-probe"
"$BUILD_OUT/native-pytorch-probe/pytorch_cuda_discovery_probe"
```

此路径使用 Clang 的实际编译器标识和 CMake 本地 CUDA 对象规则。 PyTorch 模块导入 SDK 的 Mach-O 库并检查 CUDA 12.9 头文件。 探测器装入 cuDNN 9.28.1 并与 RTX 3080. 上的 513 向量加法输出匹配。 完整的 PyTorch 源也配置并生成了 `USE_CUDA`、 `USE_CUDNN`、 `USE_NVRTC` 和 `BUILD_PYTHON` 目标。本地的 `torch_cuda` 目标编辑了 Hardshrink 和 Softshrink CUDA 对象。 将这些对象连接到 [ATen 主机带](PYTORCH-ATEN.md) 中，传递了 1,025 毗连值和 129 平面值的前向和后向 Hardshrink 测试。 Darwin CUDA 链接规则使用 `-Wl,-no_fixup_chains` 来重新标定 Clang 的胖子包装指针。 对于完整的 `torch_cuda` 链接，也使用 Xcode 的 `-Wl,-ld_classic`。本地的 Python 3.12 扩展校验了 CUDA 初始化、 矢量算术、 跨流事件、 图重放、 SVD、 元素自动升级和 FP32 cuDNN 关于 RTX 3080. 的演化训练。 冒烟测试同时运行 cuDNN、 cuSOLVER 和经典 cuBLAS 两个主机线调用。 它检查了 FP32 矩阵产品和梯度，以及用于单矩阵和批次的实数和复数的 LU 解析和梯度。 [框架覆盖面](SDK-API-VALIDATION.md#pytorch-cuda-toolchain-on-intel-macos)

缩放的点积关注度检查强制使用一个后端，并用独立的 CPU FP32 引用来比较 FP16 或 BF16 CUDA 结果。 训练案例还比较查询、 密钥和值梯度。 默认套件包括因果和非因果的 cuDNN 推理以及通过 PyTorch 捆绑的前端进行的训练，包括急切的Dropout训练和 CUDA 图重播。弃置装置从身份值矩阵上推断隐藏掩码，使用该掩码计算 CPU FP32 梯度，并检查种子可重复性和生成器可偏移性。 默认还包括通过 PyTorch 数学后端进行因果关系训练。 数学案例包括单个选择时的非因果训练。cuDNN案例还检查FP16和BF16中的广播添加面罩、每批和每头添加面罩和布林面罩。完全遮盖的查询行的输出和查询梯度为零，完全遮盖的批次也有零密钥和价值梯度。蒙面Dropout案例包括热心执行中的完全蒙面行和CUDA图重播，包括发电机推进和与CPUFP32参考文件的比较。

```sh
python3 tests/pytorch-toolchain/pytorch_python_smoke.py "$TORCH_PYTHON_ROOT" \
  --case cudnn-sdpa-fp16 --case cudnn-sdpa-bf16
python3 tests/pytorch-toolchain/pytorch_python_smoke.py "$TORCH_PYTHON_ROOT" \
  --case cudnn-sdpa-fp16-dropout-causal --case cudnn-sdpa-bf16-dropout-causal-capture
python3 tests/pytorch-toolchain/pytorch_python_smoke.py "$TORCH_PYTHON_ROOT" \
  --case cudnn-sdpa-fp16-mask-broadcast --case cudnn-sdpa-bf16-mask-dropout-capture
python3 tests/pytorch-toolchain/pytorch_python_smoke.py "$TORCH_PYTHON_ROOT" \
  --case cudnn-sdpa-fp16-all-blocked-batch \
  --case cudnn-sdpa-bf16-mask-dropout-fully-masked-row-capture
```

通过包含 `torch/` 软件包的目录，运行 Python GPU 测试镜像以对抗现有的本地 PyTorch 安装。

```sh
PYTHONPATH="$TORCH_PYTHON_ROOT" python3 \
  tests/pytorch-toolchain/pytorch_python_smoke.py "$TORCH_PYTHON_ROOT"
```

<a id="bf16-batchnorm-training-through-cudnn"></a>
### 通过cuDNN进行BF16 BatchNorm训练

在为此 SDK 构建 PyTorch v2.8.0 源之前应用可选补丁。 它选择 cuDNN 用于 rank-4 BF16 训练，使用 FP32 affinde 10ors。 FP32 和 FP16 行为遵循标准路径。 其他 BF16 配置保留 PyTorch 的本地发送。

```sh
git -C "$PYTORCH_SOURCE" apply "$PWD/tests/pytorch-toolchain/pytorch-v2.8.0-nvk-bf16-batchnorm.patch"
```

建筑 PyTorch 后，从无包装的 SDK 中运行固定，并选择了 SDK 库。 它检查毗连和频道最后的布局、 cuDNN 发送边界、 前进输出、 输入和折叠梯度，并更新 FP64 引用的运行统计数据。

```sh
PYTHONPATH="$TORCH_PYTHON_ROOT" python3 \
  tests/pytorch-toolchain/pytorch_batchnorm_training.py "$TORCH_PYTHON_ROOT" --dtype bf16
```

PyTorch CUDA 规则默认地设置 `NVK_CUDA_HOST_ABI_COMPAT_VERSION=17` 来匹配 PyTorch CXX 对象所使用的苹果Clang 编译器的 C++ ABI。 包装器仅将此设置传送到主机前端。 为不同的主机编译器明确设置变量。 带有完整的 PyTorch 检出，用 `-DTRY_PYTORCH_HOST_ABI=ON` 配置探测器，并构建 `pytorch_tensorbase_abi_probe` 对象以检查 `TensorBase::const_data_ptr` 符号。

PyTorch `CUDA::nvtx3` 接口目标还包含真实 NVIDIA NVTX3头文件的目录。 CMake 依赖性检查验证 `nvtx3/nvtx3.hpp`, 包括当 `nvtx3_dir` 已经在缓存中时，所以 CUDA 配置文件源使用供应商执行而不是根根。
