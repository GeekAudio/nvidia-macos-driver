<p align="center">
  <img src="cuda/inference/assets/hackintosh-cuda-mark.png" width="112" alt="Hackintosh-cuda logo">
</p>

<h1 align="center">Hackintosh-cuda</h1>

<p align="center">
  <a href="#install-and-run">Install</a> · <a href="#gpu-support">GPU support</a> · <a href="#training-and-fine-tuning">Training</a> · <a href="#简体中文">简体中文</a>
</p>

Hackintosh-cuda runs local large language models on NVIDIA GPUs under Intel
x86-64 macOS. The inference release includes llama.cpp, the CUDA compatibility
libraries it uses, and the NVK renderer. Development is focused on local GGUF
inference, GPU compatibility, and performance.

## GPU support

| GPU | PCI ID | CUDA target | Inference support |
| --- | --- | --- | --- |
| GeForce RTX 3080 10 GB | `10de:2206` | `sm_86` | Supported in the release. On x86-64 macOS 26.7.4, llama.cpp b12921 ran Qwen3-8B Q4_K_M with all 37 layers on the GPU. [NullMoth v3.2 NVK comparison](cuda/INFERENCE-COMPATIBILITY.md#nullmoth-v32-renderer) |
| GeForce RTX 4060 Ti | `10de:2803`, `10de:2805` | `sm_89` | The 8 GB `10de:2803` board passed native `vector_add` numerical and guard checks with system 3.0.5 and bundled NVK. A community set of 95 PTX-retargeted images imported 95/95 with bundled NVK and 26/95 with system 3.0.5. Those counts are import-only. Library kernel numerics and model inference remain pending. [Kernel release](https://github.com/manmuouo/hackintosh-cuda-sm89-kernels/releases/tag/v1) · [Hardware results](https://github.com/GeekAudio/Hackintosh-cuda/issues/1#issuecomment-7410227230) |
| GeForce RTX 5080 16 GB | `10de:2c02` | `sm_120` | Preview profile using the installed NVK renderer. The community reported native vector, matrix and model inference passes on RTX 5080. See the [compatibility details](cuda/INFERENCE-COMPATIBILITY.md). |
| GeForce RTX 5060 8 GB | `10de:2f06` | `sm_120` | Blackwell preview from v0.2.1. Community vector execution passed. Full-model testing of the package is pending. [Evidence](cuda/GPU-EVIDENCE.md#rtx-5060-blackwell-kernel-results) |

The verified application is llama.cpp. Other GGUF models, quantizations, and
context sizes require testing on the intended configuration. Ollama requires
separate CUDA backend validation. See the [compatibility details](cuda/INFERENCE-COMPATIBILITY.md).

## Install and run

Use the [stable inference release](https://github.com/GeekAudio/Hackintosh-cuda/releases/latest)
for RTX 3080, or the [combined RTX 3080, RTX 5080, and RTX 5060 preview](https://github.com/GeekAudio/Hackintosh-cuda/releases/tag/v0.2.1)
with the
[NVIDIA macOS driver](https://github.com/GeekAudio/nvidia-macos-driver) already
working. Download the release ZIP, check the SHA-256 in the release notes,
extract it and run `bash ./install.sh`. Bring your own GGUF model. The
[installation guide](cuda/inference/README.md) includes the full commands,
device check and rollback.

## Training and fine-tuning

**Can I train or fine-tune a model with Hackintosh-cuda?** The release ZIP
supports local GGUF inference with llama.cpp only. Full-model training, LoRA,
and QLoRA are experimental. On RTX 3080, the experimental SDK has verified
selected PyTorch and cuDNN operators. End-to-end model training and fine-tuning
still need validation. The
[training guide](cuda/experiments/TRAINING.md) explains how to reproduce an
operator test and how to deploy a model trained on a supported CUDA system.

- [GPU porting guide](cuda/GPU-PORTING.md) and [hardware evidence collection](cuda/GPU-EVIDENCE.md)
- [Report a GPU port, inference failure, or performance result](https://github.com/GeekAudio/Hackintosh-cuda/issues/new/choose)
- [SDK source and build guide](cuda/README.md), [API test coverage](cuda/COMPATIBILITY.md), [license](LICENSE), and [third-party notices](NOTICE)

## 简体中文

Hackintosh-cuda 用于在 Intel x86-64 macOS 上通过 NVIDIA 显卡部署本地大模型。
推理发布包包含 llama.cpp、它调用的 CUDA 兼容库和 NVK 渲染器。开发仅推进本地
GGUF 模型推理、显卡兼容和推理性能。

### 显卡支持

| 显卡 | PCI ID | CUDA 目标 | 推理支持 |
| --- | --- | --- | --- |
| GeForce RTX 3080 10 GB | `10de:2206` | `sm_86` | 正式支持。x86-64 macOS 26.7.4 上，llama.cpp b12921 运行 Qwen3-8B Q4_K_M，37 层全部卸载到 GPU。[NullMoth v3.2 原版 NVK 对照](cuda/INFERENCE-COMPATIBILITY.md#nullmoth-v32-原版渲染库) |
| GeForce RTX 4060 Ti | `10de:2803`、`10de:2805` | `sm_89` | 8 GB（`10de:2803`）使用系统 3.0.5 和包内 NVK 均通过原生 `vector_add` 数值及边界检查。社区提供的 95 个 PTX 重定向镜像在包内 NVK 导入 95/95，在系统 3.0.5 导入 26/95。计数仅代表模块导入，尚无全部库内核数值测试或整模型推理验证。[内核发布](https://github.com/manmuouo/hackintosh-cuda-sm89-kernels/releases/tag/v1) · [真机结果](https://github.com/GeekAudio/Hackintosh-cuda/issues/1#issuecomment-7410227230) |
| GeForce RTX 5080 16 GB | `10de:2c02` | `sm_120` | 预览支持，使用已安装驱动的 NVK 渲染器。社区报告通过原生向量、矩阵和模型推理测试。见[兼容详情](cuda/INFERENCE-COMPATIBILITY.md#简体中文)。 |
| GeForce RTX 5060 8 GB | `10de:2f06` | `sm_120` | v0.2.1 提供 Blackwell 预览支持。社区真机向量测试已通过，整模型推理待验证。[测试记录](cuda/GPU-EVIDENCE.md#rtx-5060-blackwell-内核实测) |

已验证的应用为 llama.cpp。其他 GGUF 模型、量化格式和上下文长度需按配置验证，
Ollama 需要单独验证 CUDA 后端。详见[兼容性说明](cuda/INFERENCE-COMPATIBILITY.md)。

### 安装与运行

确认已有工作的 [NVIDIA macOS 驱动](https://github.com/GeekAudio/nvidia-macos-driver)，
并按[显卡支持表](#显卡支持)核对显卡。RTX 3080 可选
[稳定版](https://github.com/GeekAudio/Hackintosh-cuda/releases/latest)或
[RTX 3080、RTX 5080 与 RTX 5060 整合预览版](https://github.com/GeekAudio/Hackintosh-cuda/releases/tag/v0.2.1)，
RTX 5080 和 RTX 5060 请选择整合预览版。下载 ZIP，核对发布说明中的 SHA-256，再解压并运行
包内的 `bash ./install.sh`。准备自己的
GGUF 模型。[安装指南](cuda/inference/README.md)提供完整命令、显卡检查和回滚方法。

### 训练与微调

**Hackintosh-cuda 能训练或微调模型吗？** 发布的 ZIP 仅支持通过 llama.cpp
运行本地 GGUF 模型。全量训练、LoRA 和 QLoRA 属于实验范围。实验 SDK 已在
RTX 3080 上验证部分 PyTorch 和 cuDNN 算子，整模型端到端训练及微调仍待验证。
[训练支持说明](cuda/experiments/TRAINING.md#简体中文)提供算子复测方法，以及
在受支持的 CUDA 环境训练后如何部署模型。

- [显卡移植指南](cuda/GPU-PORTING.md)与[适配资料提取](cuda/GPU-EVIDENCE.md)
- [提交显卡适配、推理故障或性能结果](https://github.com/GeekAudio/Hackintosh-cuda/issues/new/choose)
- [SDK 源码与构建指南](cuda/README.zh-CN.md)、[API 测试覆盖](cuda/COMPATIBILITY.zh-CN.md)、[项目许可](LICENSE)和[第三方声明](NOTICE)
