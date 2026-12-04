# cuBLASLt 单内核 GEMM 测试镜像

[English](README.md)

`gemm.cu` 对批量 GEMM 的每个输出元素使用一个线程。对于 FP32、FP16 和 BF16
存储，它采用 FP32 累加和原生 PTX 转换及 FMA。矩阵步长以元素计，A、B、C 和 D
分别设置。主机将转置和行主序或列主序转换为逻辑矩阵 A[M,K]、B[K,N] 和 C/D[M,N]
的行列步长。输入轴步长为零表示沿轴广播，也包括 `C` 的行、列或批次步长为零。
主机必须拒绝输出区重叠，并核对地址和网格范围。

启动时按值传入一个 `nvk_cublaslt_gemm_params` 参数，大小为 192 字节、
按 8 字节对齐。每块 128 线程，块数为 `ceil(batch_count * m * n / 128)`。
`beta == 0` 时跳过读取 C，`alpha == 0` 或 `k == 0` 时跳过读取 A 和 B。
`d_type` 单独决定舍入后的输出存储类型。GELU 和 GELU_BIAS 在舍入前按 FP32 计算。
可选偏置沿 D 的行索引，可以单独设置批次步长和存储类型。

## 重新构建

使用 Apple Clang 的 CUDA 仅设备模式及支持 NVPTX 的 LLVM `llc`。
编译指定 PTX ISA 8.0，以使用原生 BF16 转换指令。仓库中的 cubin 由 NVIDIA
nvJitLink 从 PTX 链接生成，生成过程无需 GPU。

```sh
OUTPUT_DIR=$(mktemp -d)
CLANG=/path/to/apple/clang LLC=/path/to/llvm-22/llc \
  ./cuda/kernels/cublaslt/build_ptx.sh "$OUTPUT_DIR/gemm.ptx"
./cuda/kernels/cublaslt/build_cubin.sh \
  /path/to/ptxjit /path/to/libnvJitLink.so.12 \
  "$OUTPUT_DIR/gemm.sm_86.cubin" "$OUTPUT_DIR/gemm.ptx"
```

`verify_cubin.py` 检查 PTX 入口与目标、CUDA ELF 目标和
`EIATTR_KPARAM_INFO` 参数大小。验证可重复构建时，将 `rebuild.sh`
生成的结果保存到两个独立目录，比较 PTX 和 cubin 的哈希。
主机 ABI 见 `gemm_abi.h`，入口为 `nvk_cublaslt_gemm`。默认镜像路径为
`cuda/kernels/cublaslt/gemm.sm_86.cubin`，可用 `NVK_CUBLASLT_GEMM_CUBIN` 覆盖。

## 传统 cuBLAS 设备指针数组

`gemm_batched_ptrarray.cu` 实现 `cublasGemmBatchedEx` 在设备侧的矩阵指针查询。
主机向句柄选定的流提交一个内核。流依赖满足后，内核从设备内存读取
`Aarray[i]`、`Barray[i]` 和 `Carray[i]`，因此调用方可以用另一个流产生数组，
再用事件建立依赖。主机检查数组存储在已注册的设备分配范围内。各成员地址必须有效，
输出矩阵不得重叠。CUDA 将输出矩阵重叠规定为未定义行为。

此 SDK 路径支持实数 FP32、FP16 和 BF16 输入、FP32 累加、FP32 或同类型输出，
使用主机端 alpha/beta 标量及默认 GEMM 算法。80 字节的设备启动 ABI 见
`gemm_batched_ptrarray_abi.h`。两个 GEMM 内核都使用 `gemm_device_helpers.h`
中的转换和 FMA 辅助函数。

用仓库脚本重建指针数组的 PTX 和 cubin。

```sh
CLANG=/path/to/clang LLC=/path/to/llc \
  ./cuda/kernels/cublaslt/build_ptrarray_ptx.sh
./cuda/kernels/cublaslt/build_ptrarray_cubin.sh \
  /path/to/ptxjit /path/to/libnvJitLink.so.12
```

后端从现有 cuBLASLt 内核旁加载 `gemm_batched_ptrarray.sm_86.cubin`。
可通过 `NVK_CUBLAS_GEMM_BATCHED_EX_CUBIN` 显式指定位置。构建验证器检查
PTX 入口和 80 字节 ELF 参数 ABI，无需运行 GPU。
CUDA 12.9 的接口约定见 NVIDIA [cuBLAS 参考文档](https://docs.nvidia.com/cuda/archive/12.9.0/cublas/index.html#cublasgemmbatchedex)。
