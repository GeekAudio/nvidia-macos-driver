<a id="cublas-single-precision-batched-strsm"></a>
# cuBLAS 求解测试记录

[English](CUBLAS-SOLVES.md)

存档开发参考。 范围请见 [实验索引](README.md)。

`cublasStrsmBatched` 由每个独立的右手侧的 GPU 线程执行。 线程使用设备驻留 A 和 B 指针阵列向前或后向进行替换，鼠标手柄所选的流中读取这些阵列。 FP32 支持左和右的解答、 上和下矩阵、 N/T/C 操作、 单位或非单位对角。 反向操作不缩放 ;STRSM在解析前适用`alpha`至B,如cuBLAS所述。

当前内核的目标为 sm_86。 它不向主机复制指针数列条目，也不使用 CPU 后退。 调用者必须在这些数组中提供有效的设备矩阵。 执行时验证了指针数组分配范围，但没有在主机上拆分其成员。

重建经核实的固定线，使用

```sh
cuda/kernels/cublas/rebuild_strsm.sh
```

脚本接受 `CLANG`、 `LLC`、 `BUILD_DIR`、 `NVJITLINK`、 `PTX_OUTPUT` 和 `CUBIN_OUTPUT` 的覆盖。 `build_strsm_ptx.sh` 校验条目参数大小；`build_strsm_cubin.sh` 校验链接的 ELF 项和 `KPARAM_INFO`。

<a id="typed-trsm-entry-points"></a>
## TRSM型入境点

输入的 TRSM 内核组加上 `cublasStrsm_v2`、 `cublasDtrsm_v2`、 `cublasCtrsm_v2` 和 `cublasZtrsm_v2`, 加上 D/C/Z 分批的入口。 它重新使用单线右侧替代模型。 内核支持左侧和右侧的解析、 N/T/C 操作、 单线和非单线对角以及主机或设备alpha斜体。 复杂的 C 操作将矩阵组合起来；真正的 C 操作遵循 T 语义。

将 A 和 B 指针数列留在设备上，并在选中的句柄流中读取。 主机验证了指针阵列的分配，但无法验证存储在这些阵列中的每个设备指针。 执行目标 sm_86 ; 其内核构建脚本检查 PTX /cubin 条目布局并拒绝线索本地存储。

重建输入的内核工艺品：

```sh
cuda/kernels/cublas/build_trsm_typed.sh
```

<a id="batched-lu-factorization-and-solve"></a>
## 捆绑 LU 系数化和解析

分批的 LU 内核组为 sm_86 执行 `cublasS/D/C/ZgetrfBatched` 和 `cublasS/D/C/ZgetrsBatched`。 它将 `Aarray` 和 `Barray` 保留为 GPU - 居民设备指针阵列。 相连的 `PivotArray` 和 `devIpiv` 缓冲带包含 `n * batchSize` 单基点；一个空点点要求无浮点因数化或解析。 `getrfBatched` 写入一个设备 `infoArray[batch]`; `getrsBatched` 通过单个主机 `info` 输出报告参数状态。复杂解答支持 N/T/C, 包括同源转换。

重建并校验 S/D/C/Z 内核条目

```sh
cuda/kernels/cublas/rebuild_lu_batched.sh
```

脚本核查 PTX /cubin 的所有八个条目及其 56-byte 参数块。 GPU 比较固定点为 `cuda/tests/cublas_lu_batched_gpu.c` ; 它包含支引系数化、 每批单项信息、 解析、 复杂共和转换和空对流。 在设定正式 CUDA 12.9 包含该脚本描述的指令覆盖符后，构建其主机对象和 cuBLAS ABI 官方的 `cuda/tests/build_cublas_lu_batched_host_fixtures.sh` 声明。

<a id="batched-qr-factorization"></a>
## 捆绑的 QR 乘数化

`cublasSgeqrfBatched` , `cublasDgeqrfBatched` , `cublasCgeqrfBatched` 和 `cublasZgeqrfBatched` 对设备驻留的每个列主矩阵应用Householder QR `Aarray` 设备驻留 `TauArray` 每个矩阵包含一个指针，每个矢量存储 `min(m, n)` 反射系数。 主机 `info` scalar 报告参数校验 ( `0` 对于无效参数和负参数位置；数字级不报告此值 API 。排名不全和零的矩阵仍然酌情获得QR乘数，其中含有零反射器。

sm_86内核每矩阵启动一个块，读取句柄流上的指针表，并保存柱状。

```sh
cuda/kernels/cublas/rebuild_geqrf_batched.sh
```

主机测试用例根据 NVIDIA 的官方 cuBLAS / CUDA 头文件编译，并检查导出 ABI。 数值测试客户端重建 Q 和 R 用于 S/D/C/Z 输入，包括级别不合格和零矩阵，然后校验挂贴、 零批处理和无效参数位置。

<a id="batched-least-squares-solve"></a>
## 平方平方平方平方平方平方平面

`cublasS/D/C/ZgelsBatched` 支持未转换的超定系统( `m >= n` )。 设备指针表格包含列主轴 `Aarray` 和 `Carray` 矩阵。 每个 `Carray` 矩阵为 input/output : 其领先的 `n` 行接收解决方案，其剩余的 `m-n` 行包含已变换的剩余部分。 `Aarray` 被套接器 QR 系数覆盖。主机 `info` 输出报告参数验证；可选设备 `devInfoArray` 汇报每个 `R` 系数中基于一的首个对角。 系统缺陷跳过三角分割，留下转换后的右侧供诊断使用。

sm_86 执行程序将 QR 引信，`Q^H` 应用到每个右侧，每批中一个区块的检测和三角背替换。 它接受一个空 `devInfoArray`, 处理 `nrhs == 0`, 并清除 `devInfoArray` 零列系统。 重建和 ABI - 检查所有四个条目

```sh
cuda/kernels/cublas/rebuild_gels_batched.sh
```

GPU测试镜像比较了S/D/C/Z的实际和复杂的最不平方解决办法和剩余规范，检查了低级报告与垫板，并对主机ABI与NVIDIA的正式标头进行了验证。
