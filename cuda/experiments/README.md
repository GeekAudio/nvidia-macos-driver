# Archived experiments and SDK regression records

[简体中文](#简体中文)

Development is scoped to local LLM inference on supported configurations.
This directory preserves earlier experiments and their reproducible evidence.
Training, fine-tuning, and experimental framework integration are outside the
development and release scope. Production inference installation starts at
the [inference guide](../inference/README.md).

| Record | Contents |
| --- | --- |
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
历史训练、反向传播、PyTorch 移植和独立 SDK 测试的文档集中在本目录，原有源码和
测试入口保留用于复现。下载安装请从[推理指南](../inference/README.md)开始。
