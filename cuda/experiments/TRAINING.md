# Training and fine-tuning support

[简体中文](#简体中文)

| Workload | Support |
| --- | --- |
| Local GGUF inference with llama.cpp | Supported configurations are listed in the [inference compatibility guide](../INFERENCE-COMPATIBILITY.md). |
| PyTorch CUDA and cuDNN operator tests | The [archived PyTorch 2.8 toolchain](PYTORCH-TOOLCHAIN.md) records GPU results on RTX 3080 for selected operations, including convolution gradients, scaled dot-product attention, and BF16 BatchNorm. |
| Full-model training, LoRA, and QLoRA | Experimental. These workloads have no validated end-to-end configuration on Hackintosh-cuda. QLoRA also requires a compatible quantized training backend. [PEFT quantization guide](https://huggingface.co/docs/peft/developer_guides/quantization) |

## Train on CUDA and deploy the model on macOS

1. Run training on a supported PyTorch CUDA configuration with a compatible
   NVIDIA GPU. Save the model weights, configuration, and tokenizer. For LoRA
   or QLoRA, retain the adapter and the exact base-model revision.
   [PyTorch installation guide](https://pytorch.org/get-started/locally/)
2. Export a full model for conversion to GGUF. For adapter-based training,
   merge the adapter into the matching base model when the method and weight
   format support merging. Convert the exported model with llama.cpp and,
   if needed, quantize the GGUF to fit available VRAM. Confirm that the
   architecture and quantization are supported by the target llama.cpp build.
   [PEFT checkpoints](https://huggingface.co/docs/peft/developer_guides/checkpoint#merge-the-weights),
   [llama.cpp conversion and quantization](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md)
3. Copy the GGUF to the Hackintosh and follow the inference setup. Run a
   fixed test prompt and record the CUDA device and layer offload count.
   [Inference guide](../inference/README.md)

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

The fixture checks cuDNN dispatch. It compares outputs, gradients and running
statistics with an FP64 reference for contiguous and channels-last tensors.
It requires compute capability 8.6 and defaults to cuDNN 9.28.1. Look for
`PASS` for BF16 dispatch and for both layouts.
[PyTorch CUDA validation record](SDK-API-VALIDATION.md#pytorch-cuda-toolchain-on-intel-macos)

## Report a training experiment

Include the GPU and VRAM, macOS and NVK versions, SDK and framework revisions,
model or base model, dtype, quantization backend, batch size and context
length. Share the shortest repeatable command and the first error if it fails.

For a successful model run, record several repeatable steps with finite loss
and gradients. Show the CUDA device of the trainable parameters and gradients
and verify that an optimizer step changes the intended parameters. For LoRA
or QLoRA, identify the adapter parameters that changed. Include any CPU offload,
peak GPU memory, and checkpoint save and resume results when measured.

## 简体中文

| 工作负载 | 支持范围 |
| --- | --- |
| 通过 llama.cpp 运行本地 GGUF 模型 | 支持配置见[推理兼容列表](../INFERENCE-COMPATIBILITY.md#简体中文)。 |
| PyTorch CUDA 和 cuDNN 算子测试 | [PyTorch 2.8 工具链归档](PYTORCH-TOOLCHAIN.zh-CN.md)记录了 RTX 3080 上部分算子的 GPU 结果，包括卷积梯度、缩放点积注意力及 BF16 BatchNorm。 |
| 全量训练、LoRA 和 QLoRA | 实验范围。Hackintosh-cuda 暂无这些工作负载的端到端验证配置。QLoRA 还需要兼容的量化训练后端。[PEFT 量化指南](https://huggingface.co/docs/peft/developer_guides/quantization) |

### 在 CUDA 环境训练，然后在 macOS 部署

1. 在有兼容 NVIDIA 显卡且受 PyTorch 支持的 CUDA 环境训练，保存模型权重、配置
   和分词器。LoRA 或 QLoRA 还需保留适配器和准确的基座模型版本。
   [PyTorch 官方安装指南](https://pytorch.org/get-started/locally/)
2. 导出可转成 GGUF 的完整模型。使用适配器时，确认训练方式和权重格式允许合并，
   再将适配器合入匹配的基座模型。用 llama.cpp 转换导出的模型，按显存需求对 GGUF
   量化，并确认目标 llama.cpp 构建支持该模型架构和量化格式。
   [PEFT 检查点说明](https://huggingface.co/docs/peft/developer_guides/checkpoint#merge-the-weights)、
   [llama.cpp 转换和量化说明](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md)
3. 将 GGUF 复制到 Hackintosh，按推理指南运行，使用固定提示词生成一段输出，并核对
   日志中的 CUDA 设备和 GPU 卸载层数。[推理指南](../inference/README.md#简体中文)

### 复测一个算子

按[工具链指南](PYTORCH-TOOLCHAIN.zh-CN.md#通过cudnn进行bf16-batchnorm训练)构建实验用 PyTorch 2.8，
应用 BF16 BatchNorm 补丁并选用匹配的 SDK 库。将 `TORCH_PYTHON_ROOT`
设为包含该构建的 `torch/` 包的目录，然后从仓库根目录
[运行测试命令](#reproduce-an-operator-test)。

脚本检查 cuDNN 分派，针对连续布局和 channels-last 布局，将输出、梯度和运行统计量
与 FP64 参考值对照。它会检查计算能力 8.6，默认要求 cuDNN 9.28.1。
查看 BF16 分派和两种布局各自的 `PASS` 结果。
[PyTorch CUDA 验证记录](SDK-API-VALIDATION.zh-CN.md#pytorch-cuda-intel-macos的工具链)

### 提交训练实验结果

附上显卡及显存、macOS 及 NVK 版本、SDK 和框架修订、模型或基座模型、
数据类型、量化后端、批大小和上下文长度。提供最短复现命令，失败时附上首个错误。

整模型运行成功时，请记录多步可重复的结果，检查损失和梯度均为有限值。记录可训练参数
和梯度所在的 CUDA 设备，并验证优化器执行一步后是否更新了预期参数。LoRA 或 QLoRA
请列明哪些适配器参数有更新。也请记录 CPU 卸载情况，以及测得的峰值显存和检查点保存、
恢复结果。
