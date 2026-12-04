# 在 macOS 上验证 llama.cpp 的 CUDA Graph

[English](README.md)

使用 llama.cpp b12921（提交 `08dc1cea9e96f2f6fab5ba0dcb29d5f2b802090d`）和
匹配的原生 x86_64 `libggml-base.dylib`。客户端用 ggml 公共 API 创建张量和两节点图，
初始化 CUDA 设备 0，上传输入，调用 `ggml_backend_graph_compute`，下载输出并逐元素与
CPU 参考值比较。客户端会核对所选后端名称。每次运行使用进程本地内存。

将 `GGML_SOURCE_DIR` 指向源码的 `ggml` 目录，`GGML_BASE_DYLIB` 指向匹配的动态库。
将构建输出写入临时目录，并从本指南所在目录构建客户端。

```sh
cmake -S . -B build -DGGML_SOURCE_DIR="$GGML_SOURCE_DIR" -DGGML_BASE_DYLIB="$GGML_BASE_DYLIB"
cmake --build build --target ggml_graph_client
```

客户端默认立即解析符号。传入原生 CUDA 后端动态库即可运行图。

```sh
build/ggml_graph_client "$GGML_CUDA_LIBRARY"
build/ggml_graph_client --scale-softmax "$GGML_CUDA_LIBRARY"
build/ggml_graph_client --rms-scale-weight "$GGML_CUDA_LIBRARY"
```

`ggml_q4k_preflight` 检查上游 Q4_K 的单 token 矩阵向量乘。它创建 FP32 权重，
用 `ggml_quantize_chunk` 量化，将原始打包字节上传到 CUDA 后端缓冲区，
再与通过 ggml 公开 Q4_K 类型特征反量化得到的 CPU 参考值比较。
每次调用检查两种激活模式。第一种用 1/256 缩放，每组 32 个值的和为零。第二种在
1/128、1/256 和 1/512 之间循环，并交替改变组和的符号，以覆盖 Q4_K 的最小值校正。
两种激活及组和均可由 Q8_1 精确表示。绝对与相对误差合并容限为
2e-4 + 2e-4 × |参考值|。默认 512 个输入和 384 个输出。第二个参数传 `256` 时检查
256 个输入。插件以 `RTLD_NOW` 加载。

```sh
cmake --build build --target ggml_q4k_preflight
build/ggml_q4k_preflight "$GGML_CUDA_LIBRARY" 256
build/ggml_q4k_preflight "$GGML_CUDA_LIBRARY" 512
```

该合成测试只执行一个含 `GGML_OP_MUL_MAT` 的图。可选的
`--gguf <model> <tensor-name>` 模式通过上游 `gguf.h` 读取指定张量元数据，
验证它为 Q4_K 矩阵，再只读取该张量的打包字节。CPU 参考使用 ggml
公开 Q4_K 的 `to_float`，与生成的激活向量做双精度点积。
测试同时运行平衡和变化两种可用 Q8_1 表示的激活。变化模式断言每组 32 个值的和均非零。
此处不加载模型其余部分，也不执行整模型推理。

对于本地 Qwen3-8B Q4_K_M，将 `QWEN_GGUF` 设为模型路径，
`GGML_CUDA_LIBRARY` 设为要测试的 CUDA 后端，`NVK_CUDA_RENDERER` 设为 SDK
的 `renderer/libvulkan_nouveau.dylib`。然后检查首层 attention query 权重。

```sh
CUDA_VK_ICD_LIBRARY="$NVK_CUDA_RENDERER" GGML_CUDA_PDL=0 \
  build/ggml_q4k_preflight "$GGML_CUDA_LIBRARY" --gguf "$QWEN_GGUF" \
  blk.0.attn_q.weight
```

记录使用下方 CMake 目标构建的完整 b12921 sm_86 插件，关闭 PDL 并立即解析符号
（`RTLD_NOW`）。RTX 3080 上，`blk.0.attn_q.weight` 使用 9,437,184 字节打包数据
完成 4096 × 4096 检查。平衡激活的最大绝对误差和相对误差分别是
1.26194209e-7、1.71696013e-4；变化激活 128/128 组的和非零，最大绝对误差和
相对误差分别为 1.54133886e-7、8.90217058e-4。结果覆盖该单个张量上的算子。

SCALE → SCALE 和 SCALE → SOFT_MAX 使用 17 × 3 FP32 张量。
RMS_NORM → MUL 使用四行、每行 4096 个 FP32 值，以及 4096 个不同的列权重，
epsilon 为 1e−6。`--lazy-probe` 仅查询符号，在初始化和 GPU 计算前返回。

## 构建上游后端

将 `NVK_CUDA_SDK_BIN` 指向 SDK 的 `bin`。按 `compile-cu-object --help`
配置外部 LLVM、Xcode SDK、CUDA 12.9 头文件、libdevice、nvJitLink 和 nvFatbin。
把 `CUBLAS_INCLUDE` 和 `NVML_INCLUDE` 指向分别含 `cublas_v2.h` 和 `nvml.h`
的官方头文件目录。NVML 只在构建时需要头文件。

```sh
cmake -S . -B full-build -DBUILD_GGML_CUDA_PLUGIN=ON \
    -DGGML_SOURCE_DIR="$GGML_SOURCE_DIR" -DGGML_BASE_DYLIB="$GGML_BASE_DYLIB"
cmake --build full-build --target ggml-cuda --parallel 2
```

该目标选中固定上游配置对应的全部 152 个编译单元，包含所选模板实例。
默认以 sm_86 构建，关闭 VMM、对等拷贝和 Flash Attention。Ada 测试使用独立的构建目录，
配置 `-DNVK_CUDA_GPU_ARCH=sm_89` 并使用以 `KERNEL_SM=89` 构建的 SDK。在配置时传
`-DGGML_CUDA_GRAPHS=ON` 可启用上游 CUDA Graph 执行路径。
严格链接会在应用启动前诊断缺失的导入。链接成功后，仍需让图客户端加载
`full-build/libggml-cuda.dylib` 检查数值执行。

`quantize.cu` 构建规则为 llama.cpp b12921 使用固定源码的多镜像流程。它要求上游文件
与 `source.sha256` 中的 `quantize.cu` 哈希完全匹配，并保持
`quantize-registration-abi.txt` 中的 38 名称 Darwin 主机注册 ABI。
编译器生成的主机模块保留全部 38 个注册及目标架构的完整原始镜像。
流程通过 `ptxjit --kernels-used` 调用 nvJitLink，将 26 个 Q8_1 入口链接进第二份镜像，
其余 12 个仍使用原始镜像，所有上游注册和内核均保留。
生成的检查验证四个已初始化的 PTX 字符串全局变量仅归 `no_device_code` 所有，
两个模块因此无需共享可变设备全局变量。

该流程针对固定源码和其主机注册 ABI。按 `compile-cu-object` 的要求设置
`NVK_CUDA_SDK_BIN`、`CUBLAS_INCLUDE`、`NVML_INCLUDE`、`NVJITLINK` 和 `NVFATBIN`。
选定 SDK 的 `bin/ptxjit`、`bin/make_nvfatbin` 是量化对象规则的依赖。
流程将完整 PTX/cubin/fatbin、选出的 Q8 镜像、目标文件和自检报告保存在生成目录，
所有验证通过后再原子切换 `current` 软链接。NVK 的 Q4 图测试使用 `GGML_CUDA_PDL=0`。

同一目标为固定版本的 `ggml-cuda.cu` 构建仅作用于主机侧的最大分配量适配。
它检查上游源码哈希，只修改设备缓冲区类型的 `get_max_size` 回调，
并调用 `libcuda_nvk` 的私有 `nvkCudaDeviceGetMaxAllocationSize`。
查询成功时取 Vulkan `maxBufferSize` 和 `maxMemoryAllocationSize` 的较小值。
临时查询失败会记录警告，沿用 ggml 原来的 `SIZE_MAX` 行为。
流程同时构建原版和适配版，并在两者针对同一架构的 PTX 和 cubin 逐字节一致后发布适配对象。
随后固定版本的 ggml 分配器按报告的上限将张量分组到缓冲区中。

构建后端目标后，再构建并运行容量探针。

```sh
cmake --build full-build --target ggml_cuda_max_allocation_preflight
full-build/ggml_cuda_max_allocation_preflight full-build/libggml-cuda.dylib "$NVK_CUDA_SDK_BIN/libcuda.dylib"
```

容量探针会对比 ggml 缓冲区类型上限与驱动的物理设备查询。它无需分配数 GiB 缓冲区或
启动内核。完整模型分配和推理另做运行时验收。

## 使用包内渲染器运行模型

在已测 Intel macOS RTX 3080 配置上，先预留 CPU 虚拟地址，再映射 GGUF。
SDK 保持保留页不可访问，并检查每个缓冲区的完整 GPU 地址范围都落在窗口内。
这个过程只占用虚拟地址空间。如果窗口已有映射，初始化失败并保留原映射。
下面的窗口对应已验证 NVK 渲染器的 8 GiB GPU 地址基址。

```sh
NVK_CUDA_VA_GUARD_RANGE=0x200000000:0x1000000000 GGML_CUDA_PDL=0 \
  "$LLAMA_BIN/llama-completion" -m "$QWEN_GGUF" --device CUDA0 -ngl 37 \
  -c 256 -b 1 -ub 1 -t 4 -n 6 --temp 0 --no-conversation --no-warmup \
  --no-display-prompt -p "The capital of France is"
```

`LLAMA_BIN` 是已准备好的工具目录，其中有 CPU 和 CUDA 插件。
对于 Qwen3-8B Q4_K_M，`-ngl 37` 将 36 个 Transformer 层和输出层交给 CUDA0。
输入嵌入仍由 CPU 映射。已测渲染器的 2 GiB 上限允许 ggml 将 4455.34 MiB GPU 权重
分散到多次分配。详见[整模型对照](../../COMPATIBILITY.zh-CN.md#验收证据与复测方法)。

<a id="verifying-cuda-graph-replay"></a>

## 验证 CUDA Graph 回放

准备好的后端目录中，`VERSION` 记录构建是否开启 CUDA Graph。
跟踪程序统计启用图的构建中的捕获、实例化、更新和启动。用测试机器的 SDK 构建跟踪库，
只在验收运行时附加。

```sh
clang -std=c11 -dynamiclib -I"$NVK_CUDA_SDK/include" trace-graph-replay.c \
    -L"$NVK_CUDA_SDK/bin" -lcudart -Wl,-rpath,"$NVK_CUDA_SDK/bin" -o "$TRACE_DYLIB"
```

将上面的模型命令改为生成 20 个 token，并为该命令设置 `DYLD_INSERT_LIBRARIES`
为 `TRACE_DYLIB`。对照保持提示和其他设置一致，使用 `GGML_CUDA_DISABLE_GRAPHS=1`。
比较生成文本和 `CUDA GRAPH TRACE` 汇总。统计为各 API 的成功调用数和总调用数。

## 验证独立算子路径

开发时可将 `BUILD_OUT` 指向可写的临时目录，并运行以下命令。

```sh
./build-operator-probe.sh
build/ggml_graph_client --run-partial-backend "$BUILD_OUT/libggml-cuda-probe.dylib"
build/ggml_graph_client --run-partial-backend --scale-softmax "$BUILD_OUT/libggml-cuda-probe.dylib"
build/ggml_graph_client --run-partial-backend --rms-scale-weight "$BUILD_OUT/libggml-cuda-probe.dylib"
```

该流程验证源码哈希，并编译六个原始上游编译单元，涵盖后端初始化、融合代码和所选算子。
诊断库和客户端在此使用延迟绑定。通过结果覆盖输出所列的图、形状和数据类型。
整模型推理须使用目标模型和后端另行执行。

## 准备本地 llama 后端

`stage-llama-framework.py` 使用 llama.cpp 工具、严格链接的后端、版本化 CUDA SDK
及匹配源码，在 SDK 旁创建 `llama-cuda-b12921-<sdk-root-name>`，拒绝覆盖已有目录。
后端使用相对 SDK 的 rpath，搬移时需同时移动生成目录和 SDK。

对于在自身 Git 检出之外构建的已核验 b12921 源码归档，配置工具时使用
`-DLLAMA_BUILD_NUMBER=12921 -DLLAMA_BUILD_COMMIT=08dc1cea`
和 `-DGGML_BUILD_COMMIT=08dc1cea -DGIT_EXE:FILEPATH=` 保留源码身份。
准备流程会用该身份校验两个重定位后的可执行文件。使用匹配的本地构建输入运行命令。

```sh
python3 stage-llama-framework.py \
  --tools-bin "$LLAMA_TOOLS_BIN" \
  --backend-build "$CUDA_BACKEND_BUILD" \
  --sdk "$CUDA_SDK_VERSION_ROOT" \
  --upstream "$LLAMA_CPP_SOURCE" \
  --output "$CUDA_SDK_PARENT"
```

只有所有检查通过才准备输出目录。检查包括三种图、宽度为 256 和 512 的 Q4_K
单 token 矩阵乘，以及各自平衡和变化的 Q8_1 兼容输入。检查从 `/` 运行，清除加载器及
后端覆盖。`llama-bench --list-devices` 在不覆盖后端路径的情况下自动发现相邻的
`libggml-cuda.so`。`VERSION` 记录 SDK 身份、构建身份、核验后的分配上限、Q4_K PDL
设置和数值结果，`SHA256SUMS` 覆盖准备好的普通文件。`.so` 软链接指向对应的
`.dylib`，并随附 llama.cpp 许可证。

Q4_K 需要当前 PDL 规避时，追加 `--q4-disable-pdl`。它只为两项 Q4_K 检查设置
`GGML_CUDA_PDL=0`，并写入 `VERSION`。图检查和 llama-bench 不使用此覆盖。
这些检查覆盖准备好的算子及设备发现。固定源码和构建规则见
[llama.cpp b12921](https://github.com/ggml-org/llama.cpp/tree/08dc1cea9e96f2f6fab5ba0dcb29d5f2b802090d/ggml/src/ggml-cuda)。
