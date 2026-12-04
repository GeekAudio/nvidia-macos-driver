# cuDNN forward operation fixtures

These SDK fixtures cover forward cuDNN operation paths. The
[inference compatibility page](../../INFERENCE-COMPATIBILITY.md) defines the
supported release workload and hardware.

| Fixture | Forward path |
| --- | --- |
| `conv2d_f32`, `conv3d` | Implicit-GEMM convolution with the tensor and filter layouts exercised by the numerical tests. |
| `batchnorm_inference_f32` | Legacy rank-4 BatchNorm with supplied statistics. FP16 data use FP32 parameters. BF16 data use BF16 parameters. |
| `softmax_f32`, `activation_f32`, `resample_f32`, `resample3d_f32` | Softmax, activation and pooling cases covered by the SDK's forward tests. |
| `sdpa_forward` | Scaled dot-product attention with the tested masks, broadcast additive bias, attention sinks, and CUDA Graph replay. |

See the [kernel ABI and historical test records](https://github.com/GeekAudio/Hackintosh-cuda/blob/main/cuda/experiments/CUDNN-KERNELS.md)
for launch layouts, rebuild commands, hashes, and experimental operations.
