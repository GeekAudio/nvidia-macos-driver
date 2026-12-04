<a id="cusolver-device-kernels"></a>
# cuSOLVER 设备内核

[English](CUSOLVER.md)

存档开发参考。 范围请见 [实验索引](README.md)。

<a id="cholesky"></a>
## 柯罗斯基

该目录包含 FP32 / FP64 列主轴 Choolesky 系数化 (`potrf`) 和解答 (`potrs`) 的本地 GPU 内核。 它们为 sm_86 编译，并通过主机库的 CUDA - on- NVK 共享队列提交。 它们不包含 CPU 解答路径。

<a id="device-launch-abi"></a>
## 设备启动 ABI

`cholesky_abi.h` 定义了参数结构。 `potrf` 精确地需要一个 128-thread CTA。 `potrs` 以每个区块的128 线程和一个 `ceil(nrhs / 128)` 区块的网格，每个右侧列有一个独立的线程。 `upper == 0` 使用下三角形；非零使用上三角形。 所有矩阵地址和主维都使用列主元素索引。

`info` 地址指向设备 `int32_t`。 `potrf` 使用标准 1-based 索引写出成功为零，或第一个 nonpositive/NaN 轴。 对于仅限信息的 `n == 0` 启动来说，0 通道复制 `reserved` 至 `info` ; 普通的非空系数忽略 `reserved`。 `potrs` 写出非空白解决方案为零，并遵循 `n == 0` 的同一信息专用公约。

`potrf`只读写选中的三角形，并留下相反的三角形和 `lda` 粘贴符。 `potrs` 只修改`B` 列的第一个 `n` 元素，保留 `ldb` 粘贴符。 `potrs` 假设 `A` 包含由 `potrf` 生成的有效因数，而不独立检查对角值。

<a id="rebuild"></a>
## 重建

使用仓库 LLVM/ PTXJIT 工具链和 NVIDIA `libnvJitLink.so.12` 的默认路径运行

```sh
./cuda/kernels/cusolver/rebuild-cholesky.sh
```

覆盖 `CLANG`、 `LLC`、 `PTXJIT`、 `NVJITLINK`、 `PTX_OUTPUT` 或 `CUBIN_OUTPUT` 以使用其他兼容的构建环境。 脚本释放 `cholesky.ptx` 和 `cholesky.sm_86.cubin` 并校验 PTX 条目和 Cubin 参数 ABI。 此主机侧产物检查不执行内核，也不在 GPU 上确定数值行为。

<a id="lu-factorization-and-solve"></a>
## LU 计数和解析

`lu_abi.h` 定义 `getrf` 和 `getrs` 的副值参数。 GETRF 使用一个 128-thread 块来选择轴线、交换行和更新跟踪矩阵。 右侧有一个线程来执行三角式解析并应用轴线。 每个解析区块在更新右侧之前先检查系数对角和对角指数。 Block 0 写入设备信息值。

系数化支持 FP32 和 FP64 矩阵，矩形范围，以及两个轴坐标宽度。 将轴线地址设为 0 以省略行换换行。 解密设置了转换标记，用于移植和同源转换真实数据。 逻辑矩阵元素使用列主索引；GPU 内核保存前导分层挂牌。

使用上面的工具链运行 `./cuda/kernels/cusolver/rebuild-lu.sh` 以重建并验证 LU 固定。 和 Cholesky 一样，此选项检查生成的镜像和参数 ABI。 使用 NVK 驱动器和 RTX 3080 运行 `make -C cuda test-cusolver-lu` 以验证设备结果。

<a id="real-qr-factorization"></a>
## 真实 QR 乘数化

`geqrf_abi.h` 定义了真实 `Sgeqrf` 和 `Dgeqrf` 的副值参数。 sm_86 内核用一个 128-thread CTA 的单列主住户QR 进行覆盖 `A` , 上面为 `R` 和斜角下为家庭矢量，每 `min(m,n)` 反射器写一个 `tau` 值，并将零写入 `info` 设备。内核保存了领先的二门形嵌套，不使用设备工作区；因此输入 `geqrf_bufferSize` 查询返回 `lwork == 0`。 它们支持 FP32 和 FP64 实数输入。 复杂 QR 和较新的通用 X APIs 此处未执行。

首次执行时，偏好在大型矩阵输送量上使用一个小的无分配内核：它将反射步骤序列并使用 CTA。 重建并静态地用 `./cuda/kernels/cusolver/rebuild-geqrf.sh` 校验 sm_86 镜像。 主机端 cubin/ABI 检查没有运行内核 ; GPU 数值 测试是 `make -C cuda test-cusolver-qr` , 一旦其构建目标被整合。

<a id="apply-real-householder-reflectors"></a>
## 应用真实的家居反射器

`Sormqr` 和 `Dormqr` 内核将 `geqrf` 反射器应用到两侧的现有矩阵中，并有可选的转换。内核保存着目的地的柱状。真正的同质转换大小写用与转换相同的反射器顺序。两种输入的工作区查询都返回零。用 `./cuda/kernels/cusolver/rebuild-ormqr.sh` 重新构建和验证 sm_86 固定件。硬件测试将结果与明确形成的 CPU Q 对比。

<a id="apply-complex-householder-reflectors"></a>
## 应用复杂的Householder 反射器

`Cunmqr` 和 `Zunmqr` 将复合体`geqrf` 生成的单质Q从两边中的任何一方应用。N 应用 Q, T 应用非同质转换 T, C 应用同质转换 H。执行使最后两项操作保持了区别，使用了复合体`tau` 和反射矢量，并保存了目的地的柱状。它的每个矢量 CTA 使用共享的内存，而不是全球工作区，所以两种键入缓冲大小查询都返回 `lwork == 0`。

以 `./cuda/kernels/cusolver/rebuild-complex-unmqr.sh` 重建并校验 sm_86 项。 静态固定检查 NVIDIA cuSOLVER ABI, 导出符号、 启动参数布局和 CPU 参考实现，用于两个精度、 left/right 应用程序和 N/T/C。 GPU 数值 固定是 `make -C cuda test-cusolver-complex-unmqr` ; 编译时不进行硬件测试。

<a id="inverse-from-a-cholesky-factor"></a>
## 与 colesky 系数反转

真实的 `Spotri` 和 `Dpotri` 内核使用 128-thread 块和 `n*n` 用于通过存储的三角因子解析的 scalar 工作区。 它们保存其他三角形和前三角形，并将第一个零对角线写入设备 `info` 作为 1-based 索引。 40-byte 启动 ABI 固定值为 `./cuda/kernels/cusolver/rebuild-potri.sh` .

<a id="symmetric-and-hermitian-eigenpairs"></a>
## 对称和埃米提亚语

`Ssyevd` 和 `Dsyevd` 解决实对称矩阵； `Cheevd` 和 `Zheevd` 解析复 Hermitian 矩阵。 每个条目都使用本地 128-thread sm_86 CTA 它只读取所选的 `uplo` 三角形，返回真实的 eigenvalue , 并保存 `lda` 垫子。 `jobz == CUSOLVER_EIG_MODE_VECTOR` , `A` 由列中的正态导体覆盖。 `jobz == CUSOLVER_EIG_MODE_NOVECTOR` , `A` 被摧毁了

遗留键入的工作区查询报告天平元素：`NOVECTOR` 的一个元素，`VECTOR` 的 `n*n` 元素。 `work` 使用矩阵天平类型( 包括 C/Z 的复杂存储) , `W` 则使用相应的真实类型。 解密需要 `lwork` 来匹配所询问的大小。设备 `devInfo` 在趋同时为零，无效的参数位置为负值，不包括控点，或 64 扫描后离对角条目数量为正值。 此单项- CTA Jacobi 执行针对中小密度矩阵。

通用 `Xsyevd` 配对使用相同的设备内核。 工作区查询以字节报告设备存储，并返回零主机工作区。 它支持 FP32、 FP64、 复杂 FP32 和复杂的 FP64 矩阵，与计算类型和真实egenvalue 匹配。 无效的参数使用通用 API 的 `info` 位置。

运行 `./cuda/kernels/cusolver/rebuild-eigen.sh` 以重新生成和静态验证 8个 88-byte 启动条目。 `make -C cuda test-cusolver-eigen-static` 检查 NVIDIA 键入和通用 ABI、 本地声明、 CPU 参考实现、 主机 API 源和生成的镜像，不启动 GPU。 `make -C cuda test-cusolver-eigen` 是GPU 数值 的固定；它检查三角形、 vector/no-vector 模式、 分类的 eigenvaly、 剩余值、 矩形，以及所有四种精度的粘贴。

输入的 `syevj` 和 `heevj` 及其分批变量暴露了通过 `syevjInfo` 对象进行容积、最大扫描和分批排序。 单个矩阵变量还报告剩余和扫描数。 `XsyevBatched` 使用通用的字节工作区界面，并总是对结果进行排序。 `make -C cuda test-cusolver-syevj` 检查了四个输入的单项矩阵呼叫以及 FP32 键入和通用批次。

<a id="bounded-real-sd-singular-value-decomposition"></a>
## 折叠真实 S/D 单值分解

`gesvd.cu`包含`m >= n`、`m <= 32`和`n <= 16`等列主矩阵的FP32和FP64单向环形雅各比 SVD内核。一个CTA使用0道用于小序号雅各比重；`work`储存A的工作副本和右单向矢量，需要 `m*n + n*n` 弧元素。主机API 返回该元素从 `gesvd_bufferSize` 中计数；它不是字节数。单个值被排序为递减值，右矢量输出为`VT`,作为内部V矩阵的转换。

源处理 `jobu` 和 `jobvt` 值 `A`, `S`, `O` 和 `N`, 包括有文件记载的限制，两者不能是 `O`。 `A` 要求全左基，`S` 要求第一个 n 单向矢量，`O` 存储 A. `rwork` 中的边向量是可选的。如果Jacobi 迭代用尽了扫瞄限制，`devInfo`为阳性，`rwork`在提供后，将获得每个左列剩余的最大未正常的柱状关系残留物。 这个残余物是Jacobi 执行过程所特有的，不是NVIDIA的算法所产生的多边形。

离线检查生成了 sm_86 CUBIN, 并验证了 PTX / ELF 号启动 ABI。 CUDA 12.9头探测器 ABI 官方检测器、 本地主机对象和 S/D 导出符号通过；纯- Python 低级和全级甲骨文测试镜像通过，两个精度都通过 RTX 3080 测试，包括所有向量模式、 重建、 移植 V 方向和保护值。`make -C cuda test-cusolver-gesvd-static` 在不启动 GPU 的情况下重新运行 ABI、主机、甲骨文和cubin 检查。 性能没有被测量。

<a id="complex-singular-value-decomposition"></a>
## 复杂单值分解

`Cgesvd`和`Zgesvd`对高柱式矩阵(`m >= n`、`m <= 32`、`n <= 16`)使用单向复变法。原sm_86内核使用混凝土内产物和相向单向旋转，按降序返回单数值，并撰写`VT = V^H`。JOBU和JOBVT支持`A`、`S`、`O`和`N`;两者均要求覆盖无效。工作区查询报告 `m*n + n*n` 复杂元素，持有 A 和右单向量的工作副本。 128-thread 区块在一个行道上执行捆绑的矩阵迭代，这有利于简单的小矩阵执行，而不是输送。

实施最多 80 扫荡。 `devInfo` 在趋同时为零，对排除控点的无效参数位置为负，或Jacobi离开相关列时为正。 NVIDIA 文档 `rwork` 改为 `n-1` 含有未调和的多角对角等离子的真实元素。 这个 Jacobi 内核没有二角中间线；在其非趋同路径上可选 `rwork` 相反，它含有每列Gram 外对角残留物。 `devInfo` `rwork` 细节是一个明显的兼容性缺口。

`./cuda/kernels/cusolver/rebuild-complex-gesvd.sh`启动PTX和sm_86CUBIN,核查88-byte启动ABIs。静态测试镜像检查了公众C/Z原型和CPU甲骨文的重建、统一性、低级和零矩阵。`make -C cuda test-cusolver-complex-gesvd`是C/Z、输出模式、保镖和流用GPU型测试镜像。10 RTX 3080个病例通过用于全级和低级输入。`make -C cuda test-cusolver-complex-gesvd-static` 检查官方的 ABI 和主机出口，加上 CPU 参考实现和 cubin 版面，但没有运行 GPU。

<a id="approximate-tall-skinny-svd"></a>
## 大约高个子SVD

`SgesvdaStridedBatched` , `DgesvdaStridedBatched` , `CgesvdaStridedBatched` ,并 `ZgesvdaStridedBatched` 计算经济 SVD 用于使用 `m >= n` 本地人 `sm_86` 执行时对每个矩阵采用单向环形叶科比旋转，从最大值到最小值的单数值，并在V(不是V H)中返回右向量。 `rank` 选择写入的值和矢量列的数量。 `NOVECTOR` 每一批都有自己的专栏大步并保存领先的地壳。 CUDA 12.9 合同限额 `n` 页：1 32768 并且要求 `batchSize*stride{A,S,U,V} <= INT32_MAX` .

输入的工作区查询报告每个矩阵旋转抓取的卡路里元素，加上主机- 留置中位区。 `info` 连接为零，64 清除后为 `n+1` , 且没有趋同。 如果 `h_R_nrmF` 不切换，执行会同步处理器流，并向主机复制一个双份剩余内容：全级报告重建剩余部分，短排级别报告签名的差数 `||U*S*V^H||F - ||S||F`。跳过空格时跳过此计算并避免主机同步。

首次实施时使用每矩阵1个128-thread CTA和串行旋转，因此它针对的是中小列计数，而不是大密度SVD输量。`./cuda/kernels/cusolver/rebuild-gesvda.sh`建造和检查了4个sm_86条目和136-byte启动ABI。`make -C cuda test-cusolver-gesvda-static`核实NVIDIA型ABI、当地申报、主机出口、CPU SVD 甲骨文和Cubin而不运行GPU。设备固定是 `make -C cuda test-cusolver-gesvda`。 12个 RTX 3080 案件通过，包括完整和短排级别、 仅限值模式、 剩余物和所有四种卡路里类型。
