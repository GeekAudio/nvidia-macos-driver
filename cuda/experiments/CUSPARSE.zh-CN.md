<a id="cusparse-coo-csr-and-csc-spmv-and-spmm"></a>
# cuSPARSE COO、CSR 与 CSC 的 SpMV 和 SpMM

[English](CUSPARSE.md)

存档开发参考。 范围请见 [实验索引](README.md)。

本地兼容库接受 COO、 CSR 和 CSC 描述符。 COO 使用一个 32- 或 64-bit 索引类型用于两个坐标阵列；CSR 和 CSC 接受单独的抵消和索引类型。 所有格式都支持零和一基指数，真实的 FP32 和 FP64 数据和计算，以及主机或设备 alpha/beta 弧。 它们执行非转换和转换，等同于转换真实数据。

SpMM 接受单行或列数密度大的B和C, 包括加插前导尺寸。 批次接受 CSR A 和密度大的 B 和 C。 单吨稀疏或密度的输入可以跨 C 批次播放。 C 批次必须断开。 默认值 CSR ALG1 和 CSR ALG2 选择器使用相同的内核。CSR ALG3 确定性选择器可用于未断开 CSR 与 A 和 B 之间未转换的 A。

CSR / CSC 内核读取SpMV 或 SpMM 中密度列中每项输出的压缩段。 COO 内核按贝特比例计算输出，然后将每个内核与 GPU 原子相协调；SpMM 计划每个坐标和密度输出列中一个任务。 COO SpMV 工作级与 `nnz` ; COO SpMM 工作级与 `nnz * dense_columns`。 原子添加顺序在运行期间可能不同。所有启动都使用选定的 CUDA 流，需要零工作区。 预处理验证描述元数据。

sm_86 SpMV 和 SpMM 镜像各自使用一个参数块，分别为 120 和 200 字节。 它们使用登记册和全球内存进行计算。 使用 Clang/LLVM 21 NVPTX 和 SDK ' s stold nvJitLink 版本重建 CSR / CSC 镜像。 使用同一工具链用 `rebuild-coo.sh` 重建 COO 镜像 ; COO SpMV 和 SpMM 以 `spmv_coo.sm_86.cubin` 和 `spmm_coo.sm_86.cubin` 的形式被排放。

```sh
CLANG=clang LLC=llc PTXJIT=./cuda/build/ptxjit NVJITLINK=/path/to/libnvJitLink.so.12 \
    ./cuda/kernels/cusparse/rebuild-spmv.sh ./cuda/kernels/cusparse spmv
CLANG=clang LLC=llc PTXJIT=./cuda/build/ptxjit NVJITLINK=/path/to/libnvJitLink.so.12 \
    ./cuda/kernels/cusparse/rebuild-spmv.sh ./cuda/kernels/cusparse spmm
```

`NVK_CUSPARSE_SPMV_CUBIN` 和 `NVK_CUSPARSE_SPMM_CUBIN` 覆盖捆绑的 CSR / CSC 镜像。 `NVK_CUSPARSE_SPMV_COO_CUBIN` 和 `NVK_CUSPARSE_SPMM_COO_CUBIN` 覆盖 COO 镜像。 兼容性库使用 CUDA 12.9.1. 中的 cuSPARSE 12.5.10 参考 ABI 的 SDK [兼容性矩阵](SDK-API-VALIDATION.md) 覆盖。 [NVIDIA SpMV API](https://docs.nvidia.com/cuda/archive/12.9.1/cusparse/index.html#cusparsespmv) 和 [NVIDIA SpMM API](https://docs.nvidia.com/cuda/archive/12.9.1/cusparse/index.html#cusparsespmm)

<a id="csr-sparse-sparse-matrix-product"></a>
## CSR 稀薄的矩阵产品

`nvk_cusparse_spgemm` 内核使用一个 248-byte 启动包。 符号阶段为不同的 CSR 输出坐标和中间产品。 数值阶段将命令列索引和 FP32 或 FP64 值输入调用器的第二个设备工作区。 主机复制阶段将在控件流上提交最后的 CSR 副本。 设置 `NVK_CUSPARSE_SPGEMM_CUBIN` 以覆盖捆绑的固定点。

```sh
CLANG=clang LLC=llc PTXJIT=./cuda/build/ptxjit NVJITLINK=/path/to/libnvJitLink.so.12 \
    ./cuda/kernels/cusparse/rebuild-spgemm.sh
```
