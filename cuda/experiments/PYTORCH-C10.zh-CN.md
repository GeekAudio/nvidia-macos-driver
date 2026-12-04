<a id="pytorch-28-c10-cuda-validation-on-intel-macos"></a>

# Intel macOS 上的 PyTorch 2.8 C10 CUDA 实验

[English](PYTORCH-C10.md)

历史实验。记录中使用相对路径的命令从[原测试目录](../tests/pytorch-c10/)运行。

此验证目标构建 PyTorch C10 基础库和 CUDA 库，将本地 CUDA SDK 作为导入的 Runtime
目标，使 C10 通过官方 CUDA 12.9 头文件使用 SDK 的 Mach-O 库。输入为 PyTorch v2.8.0
的 ba56102387ef21a3b04b357e5b183d48f0afefc7，三个外部 C10 依赖使用对应源码树中的提交。

| 来源 | 提交 |
| --- | --- |
| fmt | 40626af88bd7df9a5fb80be7b25ac85b122d6c21 |
| nlohmann JSON | 55f93686c01528224f448c19128836e7df245f72 |
| cpuinfo | 5e3d2445e6a84d9599bee2bf78edbb4d80865e1d |

将 Darwin 补丁应用在固定 PyTorch 源码的临时副本上。补丁禁用 Linux NVML 和 IPC
路径，采用 SDK 的优先级范围，并将原生可扩展分配器接到 CUDA 虚拟内存。可扩展段
使用设备本地分配，每个 VA 区域的容量受选定 NVK 渲染器的缓冲区限制。

将 PATCH 指向 pytorch-v2.8.0-darwin.patch，PYTORCH_SOURCE 指向临时源码树，
FMT_SOURCE、JSON_SOURCE、CPUINFO_SOURCE 指向匹配的源码根目录。CUDA_SDK 指向
版本化 SDK 目录，CUDA_TOOLKIT_HEADERS 为用分号分隔的 CUDA Runtime、CRT 和 CCCL
头文件目录。

```sh
(cd "$PYTORCH_SOURCE" && git apply --check "$PATCH" && git apply "$PATCH")
cmake -S . -B "$C10_BUILD" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_OSX_ARCHITECTURES=x86_64 \
  -DPYTORCH_SOURCE="$PYTORCH_SOURCE" -DFMT_SOURCE="$FMT_SOURCE" \
  -DJSON_SOURCE="$JSON_SOURCE" -DCPUINFO_SOURCE="$CPUINFO_SOURCE" \
  -DCUDA_SDK_BIN="$CUDA_SDK/bin" -DCUDA_TOOLKIT_HEADERS="$CUDA_TOOLKIT_HEADERS"
cmake --build "$C10_BUILD" --target c10_cuda_smoke
"$C10_BUILD/c10_cuda_smoke" "$CUDA_SDK/cuda/kernels/vector_add.sm_86.cubin"
PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync \
  "$C10_BUILD/c10_cuda_smoke" "$CUDA_SDK/cuda/kernels/vector_add.sm_86.cubin" --async
PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync \
  "$C10_BUILD/c10_cuda_smoke" "$CUDA_SDK/cuda/kernels/vector_add.sm_86.cubin" --async-graph
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  "$C10_BUILD/c10_cuda_smoke" "$CUDA_SDK/cuda/kernels/vector_add.sm_86.cubin" --expandable
```

四种模式均验证 C10 CUDA 设备和流的保护机制、流池及事件有序读回。
每种模式检查 258 个向量加法结果及输出区的边界保护值。原生分配器使用独立的图内存池。
直接异步模式在读回同步前释放多个流使用的分配，并用 `emptyCache()` 收缩 CUDA 内存池。
异步图模式捕获临时缓冲区和输出缓冲区的分配，在图内释放临时缓冲区，并对保留的输出
启用自动释放后回放两次。最后一次回放、可执行图销毁及输出释放后，图预留字节归零。
可扩展模式需要支持稀疏映射的 NVK 渲染器。它检查 C10 能否通过两个物理映射扩展同一段，
执行相同 GPU 工作负载，并让缓存字节归零。该记录中的 Python CUDA 集成仍待验证。
