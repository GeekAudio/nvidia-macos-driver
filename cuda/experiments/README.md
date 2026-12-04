# Archived experiments and SDK regression records

[简体中文](#简体中文)

Development is scoped to local LLM inference on supported configurations.
This directory preserves earlier experiments and their reproducible evidence.
Training, fine-tuning, and experimental framework integration are outside the
development and release scope. Production inference installation starts at
the [inference guide](../inference/README.md).

| Record | Contents |
| --- | --- |
| [Training support guide](TRAINING.md) | Release scope, the PyTorch GPU probe, and training compatibility reports. |
| [SDK build and usage](SDK-GUIDE.md), [API validation](SDK-API-VALIDATION.md), [developer SDK regression recipes](SDK-REGRESSION.txt) | Earlier compiler, sparse and dense library, GPU, and framework compatibility work. |
| [cuDNN kernels](CUDNN-KERNELS.md) | Forward fixtures and archived backward and training experiments. |
| [PyTorch toolchain](PYTORCH-TOOLCHAIN.md), [ATen](PYTORCH-ATEN.md), [C10](PYTORCH-C10.md) | Native framework build, allocator, operator, and gradient experiments. |
| [cuBLAS solves](CUBLAS-SOLVES.md), [cuFFT](CUFFT.md), [cuSOLVER](CUSOLVER.md), [cuSPARSE](CUSPARSE.md) | Standalone device fixtures and their implementation records. |
| [ggml scale](LLAMA-SCALE.md) | An early standalone operator probe. |

Fixture source and test entry points remain in their original directories so
the recorded results can be reproduced. Commands in the developer SDK
regression record use the extracted developer SDK as the working directory.

## 简体中文

项目只推进本地大模型推理适配。训练、微调和实验框架移植不在开发及发布范围内。
本目录保留历史实验及可复测的证据。下载安装请从[推理指南](../inference/README.md#简体中文)开始。

| 记录 | 内容 |
| --- | --- |
| [训练支持说明](TRAINING.md#简体中文) | 发布包支持范围、PyTorch 真机探针和训练兼容性报告。 |
| [SDK 构建和使用](SDK-GUIDE.zh-CN.md)、[API 验证](SDK-API-VALIDATION.zh-CN.md)、[开发 SDK 回归命令](SDK-REGRESSION.zh-CN.txt) | 早期编译器、稀疏和稠密计算库、GPU 及框架兼容工作。 |
| [cuDNN 内核](CUDNN-KERNELS.zh-CN.md) | 前向测试，以及已归档的反向传播和训练实验。 |
| [PyTorch 工具链](PYTORCH-TOOLCHAIN.zh-CN.md)、[ATen](PYTORCH-ATEN.zh-CN.md)、[C10](PYTORCH-C10.zh-CN.md) | 原生框架构建、内存分配器、算子及梯度实验。 |
| [cuBLAS 求解](CUBLAS-SOLVES.zh-CN.md)、[cuFFT](CUFFT.zh-CN.md)、[cuSOLVER](CUSOLVER.zh-CN.md)、[cuSPARSE](CUSPARSE.zh-CN.md) | 独立 GPU 测试镜像和对应实现记录。 |
| [ggml 缩放](LLAMA-SCALE.zh-CN.md) | 早期的独立算子探针。 |

测试源码和入口保留在原目录，便于复现结果。开发 SDK 回归记录中的命令从解压后的
开发 SDK 根目录运行。
