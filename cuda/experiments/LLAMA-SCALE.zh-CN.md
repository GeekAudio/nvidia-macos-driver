<a id="upstream-ggml-cuda-scale-acceptance"></a>
# 上游 ggml CUDA 缩放算子验收

[English](LLAMA-SCALE.md)

历史实验。记录中使用相对路径的命令，从 [原测试目录](../tests/llama-scale/) 运行的固定相对路径的命令。

这些装置在`08dc1cea9e96f2f6fab5ba0dcb29d5f2b802090d`版本中验证 llama.cpp 级操作员。

- scale_driver.c通过CUDA Driver API装载原sm_86 FP32 cubin,并直接检查其输出。
- scale_ggml_wrapper.cpp 调用 scale.cu 上游排放的原ggml_cuda_op_scale主机功能。它使用 libggml- base 创建真正的 ggml shors 和 ggml_scale_bias 操作，然后将 FP32 和 BF16 GPU 结果与 CPU 引用进行比较。

包括了上游 MIT 许可证。 上游源树和 libggml 基准二进制没有捆绑。 包装器固定键为此操作员连接了一个最小的测试上下文和辅助部件。 严格的 PDL 帮助程序需要 cudaFuncGetAttributes 报告 ptxVersion = 86 和 binaryVersion = 86. Runtime 启动和装置内核呼叫来自 SDK。

<a id="rebuild-and-run"></a>
## 重建与运行

使用钉定 llama.cpp 版本、 官方 CUDA 头文件和 NVIDIA nvJitLink / nvFatbin、 SDK CUDA - 可操作 LLVM 工具链以及 SDK 和 NVK CUDA Runtime、 Driver 和制导器的检查。 设置 rebuild-scale.sh 所记录的变量，并在提取的 SDK 外使用绝对抓取输出目录。 从包含此 README 的目录运行。

    export BUILD_OUT=/tmp/llama-scale-sm86
    export LLAMA_SOURCE_DIR=/path/to/llama.cpp
    ./rebuild-scale.sh

使用 CUDA 禁用的相同校验建立 ggml- base, 然后设置精确的库路径和 SDK 路径。

    cmake -S "$LLAMA_SOURCE_DIR/ggml" -B "$BUILD_OUT/ggml-base" \
      -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_CUDA=OFF
    cmake --build "$BUILD_OUT/ggml-base" --target ggml-base --parallel
    export GGML_BASE_DYLIB=/path/to/libggml-base.dylib
    export NVK_CUDA_SDK_BIN=/path/to/nvk-cuda-sdk/bin
    export CUDA_VK_ICD_LIBRARY=/path/to/nvk-cuda-sdk/renderer/libvulkan_nouveau.dylib
    export SCALE_OBJ="$BUILD_OUT/scale.host.fatbin.o"
    ./run_ggml_wrapper.sh

运行者需要绝对 BUILD_OUT 和 SCALE_OBJ 路径。 它会编译为 BUILD_OUT , 创建主机启动前奏，记录 object/cubin 和 SDK 库的 hashes , 启用 DYLD_PRINT_LIBRARIES , 除非 adild 装载 SDK Runtime、 Driver 和 diver, 否则会失败。 日志仍然与本地建设输出保持同步。

<a id="reference-result-and-limits"></a>
## 参考结果和限制

scale.cu上游的优化 sm_86 比例为. host. fatbin. o , SHA - 256 441013db0836b83eb4aa1c5136defb4e38dc446950e4a542acac2ea98228020e. 其嵌入的 Cubain SHA - 256 357a202a6c39136e39a60dddbd587899a8c4e0f106af56ff5ec3d3b48e0b57ec. 选定的 SDK Runtime 和 Driver+ 铸造器 481660c17917b5552cf5c06d51f2bafa694797709596d389eedb2bffb51d9b55 通过了所有 11 主机-包件案例。 FP32 与这些案例中的神器完全吻合。 257-element BF16 案例匹配精确四舍五入的位数。包括尾尺寸、加插视图、就地操作、保护值、无默认的stream/event和严格的功能属性。

此选项在测试的 sm_86 制导器上验证一个上游运算符路径。 它不核查完整的 llama.cpp 推理或完成 CUDA 兼容性。 正在对 macOS 上的 CUDA 主机折叠器进行编译，使用 NVIDIA 的不支持的 libc++ 标头覆盖。 NVIDIA 不支持此主机编译器配置。
