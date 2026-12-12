# cuDNN forward operation fixtures

[简体中文](#简体中文)

These SDK fixtures cover forward cuDNN operation paths. The
[inference compatibility page](../../INFERENCE-COMPATIBILITY.md) defines the
supported release workload and hardware.

| Fixture | Forward path |
| --- | --- |
| `conv2d_f32`, `conv3d` | Implicit-GEMM convolution with the tensor and filter layouts exercised by the numerical tests. |
| `batchnorm_inference_f32` | Legacy rank-4 and rank-5 BatchNorm with supplied statistics. The original entries keep the rank-4 ABI, and `_v2` entries carry the rank-5 ABI. FP16 data use FP32 parameters. BF16 data use BF16 parameters. |
| `transform_tensor_f32` | Legacy Tensor Transform for rank-4 and rank-5 FP32, FP16 and BF16 tensors. `v1` keeps the 80-byte rank-4 ABI and `v2` uses a 96-byte rank-5 ABI. |
| `softmax_f32`, `activation_f32`, `resample_f32`, `resample3d_f32` | Softmax, legacy activation and pooling cases covered by the SDK's forward tests. `activation_f32` keeps the rank-4 `v3` ABI and adds rank-5 `v4` entries for FP32, FP16 and BF16. |
| `sdpa_forward` | Scaled dot-product attention with the tested masks, broadcast additive bias, attention sinks, and CUDA Graph replay. |

See the [kernel ABI and historical test records](https://github.com/GeekAudio/Hackintosh-cuda/blob/main/cuda/experiments/CUDNN-KERNELS.md)
for launch layouts, rebuild commands, hashes, and experimental operations.

## 简体中文

这些开发 SDK 测试用于验证 cuDNN 前向算子。[推理兼容列表](../../INFERENCE-COMPATIBILITY.md#简体中文)
记录发布版实际支持的工作负载和硬件。

| 测试镜像 | 前向路径 |
| --- | --- |
| `conv2d_f32`、`conv3d` | 隐式 GEMM 卷积，覆盖数值测试使用的张量和滤波器布局。 |
| `batchnorm_inference_f32` | 使用给定统计量的传统四维和五维 BatchNorm。原有入口保留四维 ABI，`_v2` 入口使用五维 ABI。FP16 数据配 FP32 参数，BF16 数据配 BF16 参数。 |
| `transform_tensor_f32` | 传统 Tensor Transform，支持四维和五维 FP32、FP16、BF16 张量。`v1` 保留 80-byte 四维 ABI，`v2` 使用 96-byte 五维 ABI。 |
| `softmax_f32`、`activation_f32`、`resample_f32`、`resample3d_f32` | SDK 前向测试覆盖的 Softmax、传统激活和池化。`activation_f32` 保留四维 `v3` ABI，并为 FP32、FP16 和 BF16 增加五维 `v4` 入口。 |
| `sdpa_forward` | 缩放点积注意力，覆盖实测掩码、广播加性偏置、attention sink 和 CUDA Graph 回放。 |

启动参数布局、重建命令、哈希和实验算子见
[内核 ABI 和历史验证记录](https://github.com/GeekAudio/Hackintosh-cuda/blob/main/cuda/experiments/CUDNN-KERNELS.zh-CN.md)。
