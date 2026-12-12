<a id="cudnn-kernels"></a>
# cuDNN 设备内核实验记录

[English](CUDNN-KERNELS.md)

存档开发参考。 范围请见 [实验索引](README.md)。

二维卷积内核支持前向、输入梯度和滤波器梯度。存储类型为 FP32、FP16 或 BF16，
以 FP32 累加。三种运算均支持分组、步长、对称填充、膨胀以及 alpha/beta 缩放。
beta 为零时跳过读取输出区。

紧凑的 FP32 NCHW/OIHW 路径继续使用 v2 入口及 104 字节启动参数。
每个 cubin 另含 FP32、FP16、BF16 的三个 v3 入口。152 字节的 v3 参数在末尾追加
以逻辑 NCHW/OIHW 轴顺序排列的输入、权重和输出元素步长，可处理带行距的张量和紧凑的
OIHW 或 OHWI 滤波器。混合精度入口还支持由 FP16 或 BF16 输入写出 FP32 输出或梯度。
CUDA Graph 为每个节点按值保存参数。覆盖设备镜像时，必须导出所选入口并保持参数 ABI。

<a id="forward"></a>

## 前向

`conv2d_f32.cu` 提供 `nvk_cudnn_conv2d_f32_v2`，每个线程计算一个输出元素。
v3 变体通过元素步长完成相同计算。模式 0 为互相关，模式 1 在两个空间维度翻转滤波器，
执行数学卷积。

<a id="backward"></a>

## 反向

`conv2d_backward_f32.cu` 提供 `nvk_cudnn_conv2d_backward_f32_v2` 和三个 v3 变体。
每个线程计算一个目标梯度元素。v2 入口使用 `conv2d_f32_abi.h` 中的参数结构。

- `mode & 1` 为 0 时执行互相关，为 1 时执行含空间滤波器翻转的卷积。
- `mode & 2` 为 0 时计算 dX，为 2 时计算 dW。
- dX 模式下，`x` 指向 dX 目标，`w` 指向前向权重，`y` 指向 dY。
- dW 模式下，`x` 指向前向输入，`w` 指向 dW 目标，`y` 指向 dY。

主机须将每个张量和所选梯度目标限制在少于 2^32 个元素。线性索引和除法使用 32 位，
张量地址偏移采用 64 位算术。dX 的逆步长坐标使用无符号 32 位算术，并执行下溢和
整除检查。坐标范围须处于主机已验证的有符号 32 位范围。

<a id="3d-convolution"></a>
## 3D 变迁

`conv3d.cu` 镜像为 FP32、 FP16 和 BF16 提供了前方、输入梯度和过滤梯度条目。 每个条目都使用一个 200-byte 参数块。 区块包含输入、 过滤和输出 Exctors 的地址、 范围和元素步数，外加挂接、 步数、 放大、 组数、 模式和 FP32 缩放。 运行时选择操作和存储类型的条目。混合条目使用相同的参数块并写入 FP32 结果。 每个线索会收集一个FP32累积的目标值。

遗留式拼接通过 Nd 描述符接受对称划线。 后端计划可能提供不同的 pre/post 粘贴。 内尔斯使用预粘贴定位过滤器，并依靠远边缘的有效输出范围。 `NVK_CUDNN_CONV3D_CUBIN` 覆盖了包件 sm_86 镜像。

2D革命中使用的LLVM和nvJitLink等同的Clang的重建。

```sh
fixture=./cuda/kernels/cudnn/conv3d
./cuda/kernels/cudnn/build_ptx.sh "$fixture.cu" "$fixture.ptx"
./cuda/kernels/cudnn/build_cubin.sh ./cuda/build/ptxjit \
  /path/to/libnvJitLink.so.12 "$fixture.sm_86.cubin" "$fixture.ptx"
```

| 文件 | SHA - 256 |
| --- | --- |
| `conv3d.ptx` | `cae8a3963489873c69d63e2c84cc5be71ae95bf5cd81115c75a8e3e5e739101f` |
| `conv3d.sm_86.cubin` | `b4d480ae64adf1490aba5cd5f18b50f89457347fb56ca9d65b59f71d2bfb0f39` |

<a id="convolution-bias-gradient"></a>
## 演变偏差梯度

`nvk_cudnn_conv_bias_backward` 项减少每个线索块的一条通道，包括 128 线程和一个固定的 FP32 折射树。 它接受 rank-4 和 rank-5 输入，包括 FP32、 FP16 或 BF16 储存。 72-byte 副值参数块包含输入和目的元素步数、 FP32 alpha 和 beta 以及逻辑折射形状。 零beta跳过目标读取。

`NVK_CUDNN_CONV_BIAS_CUBIN` 覆盖sm_86 镜像包。 重建时使用 2D 变换所用的同一工具链。

```sh
fixture=./cuda/kernels/cudnn/conv_bias
./cuda/kernels/cudnn/build_ptx.sh "$fixture.cu" "$fixture.ptx"
./cuda/kernels/cudnn/build_cubin.sh ./cuda/build/ptxjit \
  /path/to/libnvJitLink.so.12 "$fixture.sm_86.cubin" "$fixture.ptx"
```

| 文件 | SHA - 256 |
| --- | --- |
| `conv_bias.ptx` | `7d9705ea9ff8f030b74ac422b42bf450d14856b3ec18cf55d6074f225576c11e` |
| `conv_bias.sm_86.cubin` | `14811b3f421f030fd2aba4e24f117aa78429f189996cc4378a8cbf0b62b21ee5` |

<a id="softmax-forward-and-backward"></a>
## 前向和反向柔软

`nvk_cudnn_softmax_v2` 按值取一个 160-byte 参数块。 256 线程的每个区块会减少一个 INSTANCE 或 CHANNEL 组。 在计算指数总和之前，向前减去最大组数。 LOG 返回转换输入减去该总和的日志。 根据前导输出 `y` 和进程梯度 `dy` , 对普通Softmax计算后方计算 `y * (dy - sum(y * dy))` 和 LOG 计算后方计算 `dy - exp(y) * sum(dy)`。主机接受 rank-4 FP32, FP16 和 BF16 描述符，并具有独立的元素节奏。 减少和缩放 FP32 , 并且将输出环绕到最接近的平面。 零 beta 跳过目标读取。

报到 PTX 和 Cubin 以苹果Clang 复制字节 21.0.0 ( clang-2100.1.1.101 ), NVPTX - 启动 LLVM `llc` 22.1.8, 和 NVIDIA nvJitLink 12.9.86. 从仓库 root 中选择重建时的编译器执行程序。

```sh
CLANG=/usr/bin/clang LLC=/path/to/llvm-22/bin/llc ./cuda/kernels/cudnn/build_softmax_ptx.sh
./cuda/kernels/cudnn/build_softmax_cubin.sh ./cuda/build/ptxjit /path/to/libnvJitLink.so.12
```

| 文件 | SHA - 256 |
| --- | --- |
| `softmax_f32.ptx` | `56bfa5842e3d8324b5b115e50e6718f2fe2efde60da5e6af52dd106573a10d97` |
| `softmax_f32.sm_86.cubin` | `62bbe934e2f82018a49eca5714f460ed2de4013f0e62fc221f874708818460ee` |

`nvk_cudnn_graph_softmax_fwd_v1` 条目需要一个 232-byte 参数块，描述四级分数和几何拉强数，最多三个 FP32 行统计。 每个线程块会降低最后一个轴以产生概率、 最大概率、 移动指数和自然值，或者 base-2 LSE。 一列负无限值为零概率和零移动指数数。

`nvk_cudnn_graph_softmax_sink_fwd_v1` 项在 248-byte 参数区块中添加了每个头的FP32 汇。 每个水槽向行统计输入一个登录点，而不使用概率输出槽。

<a id="pointwise-forward"></a>
## 向前点

点心使用 FP32 算术 ADD , SUB , MUL 和 DIV 运行于 `alpha1 * X` 和 `alpha2 * B` . EXP 和 LOG 对缩放的 X 输入应用它们的函数。 ABS , NEG , IDENTITY , SQRT , RSQRT 和 RECIPROCAL 也只读 X。 TANH , SIGMOID , ELU 和 SWISH 使用缩放 X, 带有描述符 ELU 适用情况下，可使用alpha或斯维特贝特。 MIN / MAX 默认使用数字偏好 NaN 行为，传播 NaNs 要求时，并按 PTX . ReLU 应用比例、 下层和上层剪辑、 下坡和 NAN 策略。 低坡零则返回下层剪辑，即使负无限。

原件 `nvk_cudnn_pointwise_f32` 条目用途 23 密度的卡路里参数 rank-3 或 rank-4 FP32 输出。 `nvk_cudnn_pointwise_strided_v3` 条目使用 1 160-byte 反价值启动块 rank-3 通过 rank-5 输出。它支持独立 FP32 , FP16 和 BF16 在 X、 B 和 Z 上存储，明确的元素进步，以及广播输入轴的零进步。 `nvk_cudnn_pointwise_strided_value_v1` 条目使用相同的参数布局并添加随身携带的值 FP32 在两个二进制的操作中，都会有 scalar 支持。 它的版本符号可以让旧的 subbin 不把主机 scalar 位当做设备地址。 `nvk_cudnn_pointwise_predicate_v1` 条目控点 INT32 索引生成，已签名 INT32 比较和浮动点二进制选择 160-byte 参数布局。 一个比较线索将最多八个行偏重结果的字节加到一个字节。 选择只读取所选数据操作，当输入和输出使用相同的存储类型时保存原始位。 条目共享一个 sm_86 cubin 和上下文本地模块缓存。 `nvk_cudnn_rng_bernoulli_v1` 条目使用 a 80-byte 用于生产跃进式启动块 FP32 , FP16 或 BF16 0/1 从设备或即时种子和装置偏移值。 它的菲力克斯计数器、 单词行道和比较匹配本地 SDPA 退出内核。 重建逐点镜像需要共享设备助手。 `cuda/kernels/philox4x32.h` ,按要点包含 CUDA 来源。

`nvk_cudnn_pointwise_softmax_v1` 项使用 160-byte 级的 ABI 来减法和分节点，以减法解析的注意为软式。它将一个完全遮蔽的行的分数保持在负无穷度，并在数字和分母为零时写出零概率。

重建用同样的Clang,LLVM和nvJitLink用于革命。

```sh
CLANG=clang LLC=llc ./cuda/kernels/cudnn/build_pointwise_ptx.sh
./cuda/kernels/cudnn/build_pointwise_cubin.sh \
  ./cuda/build/ptxjit /path/to/libnvJitLink.so.12
```

| 文件 | SHA - 256 |
| --- | --- |
| `cuda/kernels/philox4x32.h` | `6fcf360b96937075c35ba4cfb7f5267b0d0807822e18d34009e33d5d52c1bab6` |
| `pointwise_f32.cu` | `731fbac1d948178726b663eefa036a413bb27f08b5d31f7de0f8a4107166158a` |
| `pointwise_abi.h` | `be45b8cdd16245665fb51942c6538c615db53499b1b1eed9445393b927d610a8` |
| `pointwise_f32.ptx` | `7f7215322819a0de05f9ab452075a557f9dcee2a40c653a732d1e273a7f63b7a` |
| `pointwise_f32.sm_86.cubin` | `969c076de076800623e75c2176f67f781b5fde1f07cdae61e734d6e5611f8ac2` |

<a id="legacy-activation-forward-and-backward"></a>
## 遗产前向后向激活

`cudnnActivationForward` 和 `cudnnActivationBackward` 支持正步幅的 rank-4 和 rank-5 张量，并执行 Sigmoid、ReLU、Tanh、裁剪 ReLU、ELU 和 Swish。FP32、FP16 和 BF16 使用 FP32 计算，写回 FP16 或 BF16 时按目标类型舍入。裁剪 ReLU 使用描述符上限，ELU 使用 alpha，Swish 使用单独的 beta（默认值为 1）。两次调用都支持 alpha/beta 累积，原地调用要求布局匹配，beta 为零时跳过目标读取。独立 IDENTITY 仍不支持。rank-4 使用 `v3` ABI，rank-5 使用新的 `v4` ABI。

`nvk_cudnn_activation_v3` 按值接收 144-byte 参数块，使用 128-thread 启动并根据四个步幅计算 rank-4 偏移。`nvk_cudnn_activation_v4` 按值接收 160-byte 参数块，根据五个步幅计算 rank-5 偏移。两个入口共用 sm_86 镜像。使用 NVPTX 后端和 nvJitLink 重建：

```sh
CLANG=clang LLC=llc ./cuda/kernels/cudnn/build_activation_ptx.sh
./cuda/kernels/cudnn/build_activation_cubin.sh \
  ./cuda/build/ptxjit /path/to/libnvJitLink.so.12
```

容器时间从 PTX 和 cubin 中检查了固定值 ABI。 硬件数值验证单记录在兼容性报告内。

SHA - 256 :

- CUDA C:`960913d6e0eac96654b4049c35550f3f5818d961a8b2685e3b4e904cb06c58a5`
- 启动 PTX: `5c4d924d7e87065baae84bae90d105ce8ffd11f18d7d6646f14f679ff15436d2`
- 启动 sm_86 cubin: `074df03dbf9f62c356b7e6f2b094f1394a587c6d4e9c07cfd847a035d4c0da16`
- 激活 ABI 头文件：`0e533c739ad007b57c91c7aa813976b29db6d9cca99f090f6c40f134b0793ec0`
- rank-5 激活 ABI 头文件：`093d5985ce5549a2f94ba62c37afa2253bb31992fffa45c5760ca3cccb9a9764`

## 遗留 Tensor Transform

`cudnnTransformTensor` 保留原有的 `nvk_cudnn_transform_tensor_v1` 四维入口，参数块为 80-byte。新增的 `nvk_cudnn_transform_tensor_v2` 使用 96-byte 参数块处理五维张量。两个入口都使用 128-thread 启动、正步幅、FP32 计算以及 FP32、FP16 或 BF16 存储。目标支持 alpha/beta 累积，提交前会检查源和目标的地址范围。

两个入口共用 sm_86 镜像，重建命令与上面的激活内核相同。

SHA-256：

- Tensor transform CUDA C：`3b0873ea3c12dd57ebdb68e7bb3dfabf89dbf4fd8ff3a410421ee3b96a46bb72`
- Tensor transform PTX：`f63514a1ddb0879bb9c6c96bc78d93b4d94449040d344ca13c247040edcb9f57`
- Tensor transform sm_86 cubin：`3c0fd0560669a6dc2e00d39b8af7f777d7a39f1c4e0891edb18ed6602d8ba372`
- rank-5 Tensor Transform ABI 头文件：`373fff6f227383f503f1661e7b93fef1f41be7859f0df604cecfbf5ca561dd74`

<a id="legacy-batch-normalization-inference"></a>
## 遗留批次正常化推断

`nvk_cudnn_batchnorm_inference_f32`、`nvk_cudnn_batchnorm_inference_f16_v1` 和 `nvk_cudnn_batchnorm_inference_bf16_v1` 为 rank-4 张量使用 128-byte 参数块。`_v2` 入口为 rank-5 张量使用 144-byte 参数块。每个线程使用设备端的 scale、bias、mean 和 variance 归一化一个值。窄存储入口使用 FP32 计算并按目标存储类型舍入。FP16 入口读取 FP32 仿射参数和统计量，BF16 入口读取 BF16 仿射参数和统计量，遵循 cuDNN 9.28.1 的传统推理类型约定。参数步长让统计量沿 batch 广播，空间模式下还沿 depth、height 和 width 广播。`NVK_CUDNN_BATCHNORM_CUBIN` 可覆盖内置镜像。重建使用 LLVM 21 和 nvJitLink 12.9.86：

```sh
CLANG=clang LLC=llc PTXJIT=./cuda/build/ptxjit NVJITLINK=/path/to/libnvJitLink.so.12 \
  ./cuda/kernels/cudnn/rebuild-batchnorm-inference.sh
```

<a id="legacy-batch-normalization-training"></a>
## 遗留的批次正常化训练

`nvk_cudnn_batchnorm_training_f32_v4`、 `nvk_cudnn_batchnorm_training_f16_v1` 和 `nvk_cudnn_batchnorm_training_bf16_v1` 共享一个 280-byte 参数块，并每块启动 128 线程。 每个区块使用 FP64 累积器的共享模拟减值处理一个或多个独立的正常化组。 前方路径可以保存 FP32 平均值和逆向标准偏差，并更新运行中的统计数据。 它们的后方路径在写入单个输入梯度之前会降低比例和偏差梯度。FP16 和 BF16 装载转换为 FP32 , 并存储到 shall 存储类型。 Affine 参数和统计数据使用 FP32。 前向和反向图使用 FP32 条目，支持不同的频道，以显示比例、 偏差、 保存和运行统计数据以及梯度。 `NVK_CUDNN_BATCHNORM_TRAINING_CUBIN` 覆盖捆绑镜像。 为相同的重建脚本提供输出目录和 `training` 模式

```sh
CLANG=clang LLC=llc PTXJIT=./cuda/build/ptxjit NVJITLINK=/path/to/libnvJitLink.so.12 \
  ./cuda/kernels/cudnn/rebuild-batchnorm-inference.sh ./cuda/kernels/cudnn training
```

<a id="batch-normalization-in-a-cudnn-graph"></a>
## cuDNN 图表中的批量正常化

`nvk_cudnn_batchnorm_graph_f32` 接受 128-byte 参数块。 每个 GPU 线程处理一个或多个输出元素，并读取通过所提供参数步数的频道统计。 图表直接通过反向标准偏差。 使用 `NVK_CUDNN_BATCHNORM_GRAPH_CUBIN` 选择一个替代镜像。 重建 sm_86 固定点，使用 `graph` 模式

```sh
CLANG=clang LLC=llc PTXJIT=./cuda/build/ptxjit NVJITLINK=/path/to/libnvJitLink.so.12 \
  ./cuda/kernels/cudnn/rebuild-batchnorm-inference.sh ./cuda/kernels/cudnn graph
```

<a id="rebuild"></a>
## 重建

革命装置重建时使用苹果Clang 21.0.0和LLVM llc 22.1.8. nvJitLink 12.9.86将每个 PTX 输入连接到一个紧凑的 sm_86 cubin。 运行时通过 `VK_NVX_binary_import` 导入预建的 Cubain; 它不需要 CUDA 编译器或 JIT 链接器。

NVPTX支持的Clang和`llc`建筑加上nvJitLink12.9.86:

```sh
# Forward
CLANG=clang LLC=llc ./cuda/kernels/cudnn/build_ptx.sh
./cuda/kernels/cudnn/build_cubin.sh ./cuda/build/ptxjit /path/to/libnvJitLink.so.12

# Backward
CLANG=clang LLC=llc ./cuda/kernels/cudnn/build_ptx.sh \
  ./cuda/kernels/cudnn/conv2d_backward_f32.cu \
  ./cuda/kernels/cudnn/conv2d_backward_f32.ptx
./cuda/kernels/cudnn/build_cubin.sh ./cuda/build/ptxjit \
  /path/to/libnvJitLink.so.12 \
  ./cuda/kernels/cudnn/conv2d_backward_f32.sm_86.cubin \
  ./cuda/kernels/cudnn/conv2d_backward_f32.ptx
```

每个 2D cubin 导出一个 v2 项，带有 104-byte 参数，以及五个 v3 项，带有 152-byte 参数。 两者都为字节复制了镜像。

<a id="validation-and-limits"></a>
## 审定和限额

RTX 3080套件检查了 FP32、FP16 和 BF16 前方的输入梯度和过滤梯度，与 CPU 组群的分布参考值相对，包括音轨、 放大、 划线和两个存储版式。 遗留调用和后端 CUDA 图重播通过了 5,688 的比较。 cuDNN 前端还检查了 72 FP16/ BF16 前向输出和梯度值。

| 文件 | SHA - 256 |
| --- | --- |
| `conv2d_f32.cu` | `bdff72ddb3d97bb1bcea4c39eb590ba1153a00897018ff07bad7b6858b5e4263` |
| `conv2d_f32.ptx` | `ddc2ebb52da6176afecd7cd6a28119d28f71fbca5ba2b862100d93153e3c938f` |
| `conv2d_f32.sm_86.cubin` | `35dedbe6d75a17faa6406f81b950ed94d95b99e650e172ef5e4cd8b569ddf310` |
| `conv2d_backward_f32.cu` | `86e7fba0e7b7e919688512376904ded62527619b0b709001265a199187343f63` |
| `conv2d_backward_f32.ptx` | `4f6700197cf2a1f5f55b192409e08ff1f1c0207be9a6e8bce4fdce719c1e0bf9` |
| `conv2d_backward_f32.sm_86.cubin` | `a5f22c6041ac5e629f762989bbd145d7e6f13f336d147ca86650430f0ce35bf4` |
| `conv2d_f32_abi.h` | `e10a31219ca5a72751dfd5d9c1f0897a1300c056be016100930996134c4d9e55` |
| `conv2d_device.h` | `38c9767a11b9f00296dff24cf0513e16e92d3e1b241c0794d5581f1e1ff8dea9` |


<a id="unified-sdpa-forward"></a>
## 统一 SDPA 前向

`nvk_cudnn_sdpa_forward` 需要一个 `sdpa_forward_abi.h` 定义的 576-byte 参数块。 128-thread 块处理一个查询行和一个数值列的牌子。它计算Q和K的注意概率，并在存储加权V结果之前使用在线日志和表达式合并键砖。可选行统计用第一列的牌子写入。每行键使用与序列长度无关的固定共享存储。 选择的左侧和右对角带在键铺设前与垫圈交叉。 ABI 带有界限和每个带的可选 query/KV 长度输入。 设备 INT64 seed/offset 驱动共享的 Philox Bernoulli 面具和可选的 FP32 RNG 倾弃符。

`nvk_cudnn_sdpa_forward_bias_v1` 项使用 624-byte 参数块，包括原始远端参数和斜度偏差视图。 它在在线软式马克思前将 FP32、 FP16 或 BF16 的偏差加到缩放分数中。 广播轴使用零步。 完全遮盖的键砖增加零重，完全遮盖的行则写出零输出和指数数，最大和日志总和为负无限值。

`nvk_cudnn_sdpa_forward_sink_v1` 条目使用 640-byte 参数块来显示现有的偏差布局，加上每个查询头的 FP32 汇登录。它以零加权值初始化了该登录的在线软式最大值。可见密钥保留了其原始的退出索引。

使用 LLVM NVPTX、 `ptxjit` 工人和 nvJitLink 运行 `./cuda/kernels/cudnn/rebuild-sdpa-forward.sh`。 脚本检查 sm_86、 PTX 7.1, 参数 ABI 和可复制 PTX /cubin 字节。 SDK 软件包程序可以核查固定的支流和 ABI。 `NVK_CUDNN_SDPA_FORWARD_CUBIN` 可以覆盖捆绑的 cubin 进行本地测试。


<a id="unified-sdpa-backward"></a>
## 向后统一 SDPA

`nvk_cudnn_sdpa_backward_q`、 `_k` 和 `_v` 条目使用 `sdpa_backward_abi.h` 定义的一个 832-byte 参数块。 每个梯度砖块有一个自有块。 内核从 Q、 K 重新计算概率并保存自然log LSE。 它们使用已保存的 O 和 DO 进行行向软式衍生，并重新使用前方垫和带几何。当匹配的前端图形暴露出这些中间缓冲时，dQ 内核也写了 FP32 行衍生和 dQ 累积。 对于种子退出，所有三个内核都与前方使用的相同掩码重新生成。

版本的 `_q_bias_v1`、 `_k_bias_v1`、 `_v_bias_v1` 和 `_dbias_v1` 条目使用 952-byte 参数块。 在概率重计时，它们会给分数增加可播放的偏差。 dBias 内核会收集广播轴上未缩放的软式梯度，并写出每个输出元素的最后值。

`nvk_cudnn_sdpa_backward_dsink_v1` 项使用 992-byte 参数块。 每个区块会减少 `exp(sink - LSE) * dot(dO, O)` 的查询和对一个头的批次。 启动会从请求的操作中选择符号。 原始的 dQ、 dK、 dV 和 dBias 项可以重新使用包含水槽的 LSE。

运行 `./cuda/kernels/cudnn/rebuild-sdpa-backward.sh` 将 PTX 7.1 和 sm_86 镜像复制为 LLVM NVPTX 和 nvJitLink。 SDK 验证每个条目 ABI。 `NVK_CUDNN_SDPA_BACKWARD_CUBIN` 覆盖捆绑的镜像进行本地测试。
<a id="legacy-fusedops-bn-finalize-inference"></a>
## 遗产 FusedOps BN 最终推理

cuDNN 9.28.1. 所申报的12寿命周期功能的`cudnnFusedOps*`兼容性表面的遗留数据目前只为`CUDNN_FUSED_BN_FINALIZE_STATISTICS_INFERENCE`创建了一个计划。它以空间或空间持久性模式接受FP32 rank-4或rank-5每个通道的气压，并具有独立的可选输出尺度和偏向性气压和零工作区。对于每个频道，它计算 `eqscale = scale / sqrt(variance + epsilon)` 和 `eqbias = bias - mean * eqscale` , Epsilon 必须是至少官方最低值( cuDNN 9.28.1 中的零)。 无效输出参数只限制该输出；无康斯特参数选择 API 的文档默认值。

`build_bn_finalize_f32_ptx.sh`使用仓库LLVM NVPTX流水线，`build_bn_finalize_f32_cubin.sh`将PTX连接到sm_86 cubin和项目`ptxjit`工人和nvJitLink。`verify_bn_finalize_f32.sh`检查条目ABI并拒绝PTX local/stack存储。静态测试镜像对官方头文件进行编译，运行CPU数字孔径。可执行的GPU测试镜像是`tests/run_cudnn_legacy_fusedops_bn_finalize_gpu.sh`;GPU执行仍然是单独的验证门。

| 文件 | SHA - 256 |
| --- | --- |
| `bn_finalize_f32.ptx` | `da842c5b71e9019bc033b668c7957d5d333d2b3326421c066c4ebd153e05c0a4` |
| `bn_finalize_f32.sm_86.cubin` | `66467f7a4dd5c38ff3297f67a49401bc2797ccc494acf18a41a3bbaa58948662` |
