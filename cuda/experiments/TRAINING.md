# Training and fine-tuning support

[简体中文](#简体中文)

| Workload | Support |
| --- | --- |
| Local GGUF inference with llama.cpp | Supported configurations are listed in the [inference compatibility guide](../INFERENCE-COMPATIBILITY.md). |
| PyTorch CUDA and cuDNN operator tests | The [archived PyTorch 2.8 toolchain](PYTORCH-TOOLCHAIN.md) records GPU results on RTX 3080 for selected operations, including convolution gradients, scaled dot-product attention, and BF16 BatchNorm. |
| Full-model training, LoRA, and QLoRA | Experimental. Each workload needs its own framework build and an end-to-end GPU validation. QLoRA also depends on the quantization backend used by the trainer. [PEFT quantization guide](https://huggingface.co/docs/peft/developer_guides/quantization) |

For a supported PyTorch CUDA setup, use a Linux or Windows system with a
compatible NVIDIA GPU and follow the
[PyTorch installation guide](https://pytorch.org/get-started/locally/).
When the resulting model can be exported to a llama.cpp-compatible GGUF, use
the [inference guide](../inference/README.md) to run it on Hackintosh-cuda.

## Reproduce an operator test

Build the archived PyTorch 2.8 configuration with its BF16 BatchNorm patch and
select the matching SDK libraries as described in the
[toolchain guide](PYTORCH-TOOLCHAIN.md#bf16-batchnorm-training-through-cudnn).
Set `TORCH_PYTHON_ROOT` to the directory containing that build's `torch/`
package, then run from the repository root.

```sh
PYTHONPATH="$TORCH_PYTHON_ROOT" python3 \
  cuda/tests/pytorch-toolchain/pytorch_batchnorm_training.py \
  "$TORCH_PYTHON_ROOT" --dtype bf16
```

The fixture verifies cuDNN dispatch, outputs, gradients and running statistics
against an FP64 reference. It requires compute capability 8.6 and defaults to
cuDNN 9.28.1. A pass covers the BatchNorm configurations exercised by this
fixture.

## Report a training experiment

Include the GPU and VRAM, macOS and NVK versions, SDK and framework revisions,
model or base model, dtype, quantization backend, batch size and context
length. Share the shortest repeatable command and the first error if it fails.

For a successful model run, record finite loss and gradients, an optimizer
step on the GPU that updates trainable parameters, and several repeatable
steps. For LoRA or QLoRA, identify the adapter parameters that changed. Add a
checkpoint save and resume result when you tested it.

## 简体中文

| 工作负载 | 支持范围 |
| --- | --- |
| 通过 llama.cpp 运行本地 GGUF 模型 | 支持配置见[推理兼容列表](../INFERENCE-COMPATIBILITY.md#简体中文)。 |
| PyTorch CUDA 和 cuDNN 算子测试 | [PyTorch 2.8 工具链归档](PYTORCH-TOOLCHAIN.zh-CN.md)记录了 RTX 3080 上部分算子的 GPU 结果，包括卷积梯度、缩放点积注意力及 BF16 BatchNorm。 |
| 全量训练、LoRA 和 QLoRA | 实验范围。每种工作负载需要对应的框架构建和端到端 GPU 验证。QLoRA 还依赖训练器所用的量化后端。[PEFT 量化指南](https://huggingface.co/docs/peft/developer_guides/quantization) |

正式支持的 PyTorch CUDA 环境可在配有兼容 NVIDIA 显卡的 Linux 或 Windows
系统上配置，安装方式见
[PyTorch 官方安装指南](https://pytorch.org/get-started/locally/)。
训练产物可导出为 llama.cpp 兼容的 GGUF 时，可按
[推理指南](../inference/README.md#简体中文)在 Hackintosh-cuda 上运行。

### 复测一个算子

按[工具链指南](PYTORCH-TOOLCHAIN.zh-CN.md)构建实验用 PyTorch 2.8，
应用 BF16 BatchNorm 补丁并选用匹配的 SDK 库。将 `TORCH_PYTHON_ROOT`
设为包含该构建的 `torch/` 包的目录，然后从仓库根目录
[运行测试命令](#reproduce-an-operator-test)。

脚本检查 cuDNN 分派，并将输出、梯度和运行统计量与 FP64 参考值对照。
它会检查计算能力 8.6，默认要求 cuDNN 9.28.1。通过结果适用于脚本覆盖的
BatchNorm 配置。

### 提交训练实验结果

附上显卡及显存、macOS 及 NVK 版本、SDK 和框架修订、模型或基座模型、
数据类型、量化后端、批大小和上下文长度。提供最短复现命令，失败时附上首个错误。

整模型运行成功时，请记录损失和梯度是否为有限值、优化器在 GPU 上更新的可训练参数，
以及多步可重复结果。LoRA 或 QLoRA 请列明哪些适配器参数有更新。
如果测试了检查点保存与恢复，也请附上结果。
