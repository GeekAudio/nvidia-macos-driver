<a id="pytorch-28-aten-cuda-hardshrink-validation"></a>
# PyTorch 2.8 ATen CUDA Hardshrink 实验

[English](PYTORCH-ATEN.md)

历史实验。记录中使用相对路径的命令，从 [原测试目录](../tests/pytorch-aten/) 运行的固定相对路径的命令。

此磁带使用 `hardshrink` 及其后端操作器的未修改的 PyTorch v2.8.0 CUDA 执行程序，从 `ba56102387ef21a3b04b357e5b183d48f0afefc7` 开始。 已安装的 NVK SDK 将翻译器编译为 x86-64 Mach-O 对象，并嵌入匹配的 NVIDIA `sm_86` 镜像。构建检查源 SHA - 256 值，主机 CUDA 注册、 PTX 和 Cubin 之间的对应关系，以及根据选定的 SDK 进口的编译对象 CUDA Runtime。 [上游执行](https://github.com/pytorch/pytorch/blob/ba56102387ef21a3b04b357e5b183d48f0afefc7/aten/src/ATen/native/cuda/ActivationHardshrinkKernel.cu) [后向执行](https://github.com/pytorch/pytorch/blob/ba56102387ef21a3b04b357e5b183d48f0afefc7/aten/src/ATen/native/cuda/ActivationSoftshrinkKernel.cu)

<a id="build"></a>
## 构建

使用绝对路径进行构建输入，并使用 `bin/compile-cu-object` 版本的 `CUDA_SDK`。 以相同的 SDK 和 CUDA Runtime、 CRT 和 CCCL 头文件构建 Sibling [C10目标](PYTORCH-C10.md)。 该目标的构建目录点 `C10_BUILD`。 为 `PYTORCH_SOURCE` 保留 PyTorch v2.8.0 源树。 C10 可以使用 C10 Darwin补丁的单独副本。将 `BUILD_OUT` 设为可写临时目录，如 `cuda/build/pytorch-aten`。

在 `torchgen` 中使用 Python 3.12 和 PyYAML 和 `typing_extensions`。 如果与 `python3` 不同，该口译员使用点 `PYTHON`。 `torchgen` 生成 `BUILD_OUT/generated` 下的标头和登记源。

跟随 `"$CUDA_SDK/bin/compile-cu-object" --help` 下使用 LLVM 克劳和 `llc` 使用时 NVPTX 支持， Xcode SDK , CUDA 12.9 Runtime / CRT / CCCL / cuRAND 头文件 `libdevice.10.bc` , nvJitLink 和 nvFatbin 设置 `CUBLAS_INCLUDE` , `CUSPARSE_INCLUDE` 和 `CUSOLVER_INCLUDE` 转到正式的销售商头目录。 ATen CUDA 上下文标题进口这些申报单。

```sh
bash cuda/tests/pytorch-aten/build-kernel.sh
```

`BUILD_OUT/kernel`中的输出包括`hardshrink.o`、`shrink_backward.o`、`hardshrink/`和`shrink_backward/`镜像目录和`runtime-imports.txt`。每个镜像目录都有自己的`device.ptx`和`device.sm_86.cubin`。编译器需要与PyTorch的CUDA结构相同的半精度预处理标记，以避免与官方 CUDA头文件进行模糊的`c10::Half`比较。

<a id="run-the-public-aten-operation"></a>
## 运行公开 ATen 操作

将环境从内核结构中保留下来。 设置 `CPUINFO_SOURCE` 和 `FMT_SOURCE` 到 C10 构建所使用的相同的定点源。 主机脚本汇编了上游 ATen 源、 预案和从火炬中选择的 CUDA 登记，然后将其与内核对象和 SDK 库严格连接。

```sh
bash cuda/tests/pytorch-aten/build-host-slice.sh
"${HOST_BUILD:-$BUILD_OUT/host}/hardshrink_smoke"
"${HOST_BUILD:-$BUILD_OUT/host}/hardshrink_backward_smoke"
```

C++ 可执行的包装 CUDA 存储预分配为 ATen 发压器，并呼叫公众 `at::hardshrink_out` 条目的推理模式。 PyTorch 的发送器将 `aten::hardshrink.out` 解析到生成的 CUDA 登记，该登记使用上游 `Activation.cpp` 执行、 `TensorIterator` 和 CUDA 内核。 可执行器对照 CPU 引用器检查每一项输出，并检查分配的前缀、 后缀和补缺。测试的表单使用提供的输出张量。 分配表、 自动格化和 Python 绑定仍有待校验。

`hardshrink_backward_smoke`调用公众 C++ `at::hardshrink_backward_out` API, 后者通过生成的 CUDA 注册和上游 `shrink_backward_stub` 发送。 它检查现有输出的强度，包括相连输入量和 stride-2 FP32 阈值、 临界边缘、 NaN 和无穷度值，以及未触及的存储保护。 这只验证了后退操作器 : 它不援引 PyTorch 自动升级或验证后向图构建。分开分配后向超载和 Python 绑定还有待核实。

<a id="check-the-device-image-through-the-driver-api"></a>
## 通过 Driver API 检查设备镜像

此控制检查 FP32 内核与编译器发送的 ABI 号启动。 它使用一个 128-thread 区块和 129 输入值，跨越两个阈值。

```sh
clang -arch x86_64 -std=c11 -I"$CUDA_RUNTIME_INCLUDE" -I"$CUDA_CRT_INCLUDE" \
    cuda/tests/pytorch-aten/device_image_probe.c \
    "$CUDA_SDK/bin/libcuda_nvk.dylib" -Wl,-rpath,"$CUDA_SDK/bin" \
    -o "$BUILD_OUT/device_image_probe"
entry=$(awk '/^\.visible \.entry.*vectorized_elementwise_kernelILi4E.*EUlfE/ {
    sub(/\(.*/, "", $3); print $3; exit
}' "$BUILD_OUT/kernel/hardshrink/device.ptx")
test -n "$entry"
"$BUILD_OUT/device_image_probe" "$BUILD_OUT/kernel/hardshrink/device.sm_86.cubin" "$entry"
```

<a id="results-on-the-rtx-3080"></a>
## RTX 3080的结果

版本 SDK 和 LLVM 21.1.8 两个上游都汇编了 CUDA 内核。 前向对象有 28 主机注册名称与 PTX 条目和 cubin 文本区域；后向对象 56. SDK 提供全部七份 CUDA Runtime 这些物体所使用的进口。 `at::hardshrink_out` 和 `at::hardshrink_backward_out` 烟雾经过 FP32 或 RTX 3080 使用时 1,025 相连值和 129 向上移动值 2. 所有岗哨都保留了哨兵。后向烟雾覆盖了公共后向操作员，而不是自动升级。 Driver API 控件匹配全部 129 参考值。 重建 C10 控件匹配 258 保密结果，包括本地分配器和 CUDA 图表重放 C10 带子。

<a id="validate-aten-jiterator"></a>
## 校验 ATen 吉他手

在构建主机切片后，设定 `NVRTC_INCLUDE` 至匹配的 NVIDIA NVRTC 头文件目录。 用 SDK 的 `bin/cache-nvrtc` 建立匹配的供应商编译器和内建器。 以同样的 C10 和 SDK 输入构建并运行验证

```sh
bash cuda/tests/pytorch-aten/build-jiterator.sh
"${PYTHON:-python3}" cuda/tests/pytorch-aten/verify-jiterator.py \
  "$BUILD_OUT/jiterator/jiterator_smoke"
```

建筑使用 PyTorch 的 `CompileAndLaunchKernel`、 TensorIterator、 代码生成器、 CUDA 调高器和生成分配登记。 Darwin补丁在 LazyNVRTC 中选择 SDK Mach-O Driver 和 NVRTC 库。 测试提供了此切片所需的 CUDA 钩子。

冷却程序将连续、 投放和多输出程序编译为 `sm_86` cubins。 RTX 3080 运行检查 1,055 相连值和 133 投放值，并用两个频段进行播放，然后用 137 值进行两次输出。 第二个进程检查相同的结果，并核实孤立缓存中的所有三个文件都保留了内容和修改时间。投入和投手在行刑后检查。

<a id="full-pytorch-build-and-integration-gaps"></a>
## 完整的PyTorch构建和整合差距

未修改的 PyTorch CMake CUDA 发现失败，即使`CUDA_TOOLKIT_ROOT_DIR` 设置为版本的 SDK。 它报告缺少 `CUDA_NVCC_EXECUTABLE`、 `CUDA_INCLUDE_DIRS` 和 `CUDA_CUDART_LIBRARY`。 这里使用的工具链将单个 CUDA 翻译单位编译并使用 SDK 的 Mach-O 运行时库。

要复制存货发现，请将这个 `CMakeLists.txt` 放在空临时目录中，并用 `-DPYTORCH_SOURCE="$PYTORCH_SOURCE"` 和 `-DCUDA_TOOLKIT_ROOT_DIR="$CUDA_SDK"` 运行 CMake。

```cmake
cmake_minimum_required(VERSION 3.27)
project(pytorch_cuda_discovery LANGUAGES CXX)
set(CAFFE2_USE_CUDA ON)
include("${PYTORCH_SOURCE}/cmake/public/cuda.cmake")
if(NOT CAFFE2_USE_CUDA)
    message(FATAL_ERROR "PyTorch disabled CUDA discovery")
endif()
```

在ATen号库存中，`LazyNVRTC.cpp`号在该平台上寻找 `libcuda.so.1`和`libnvrtc.so.12`。 SDK号提供 Mach-O `libcuda_nvk.dylib`和`libnvrtc_nvk.dylib`。上面的Jiterator切片通过 C10. AcuDNN - 启用的CUDAHooks号建筑来验证Darwin和CUDA客户路径，Python Jitterator的装配仍然需要完整的 PyTorch 构建和运行时验证。

师兄 C10 利用还验证 `expandable_segments:True` 或 RTX 3080 与 SDK 微薄的虚拟内存执行。 [C10 分配器测试](PYTORCH-C10.md)
