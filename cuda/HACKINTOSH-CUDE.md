# Hackintosh-cuda

[简体中文](#简体中文)

Hackintosh-cuda runs local large language models on NVIDIA GPUs under Intel
x86-64 macOS. The inference release includes llama.cpp, the CUDA compatibility
libraries it uses, and the NVK renderer. It is intended for local GGUF inference.
Model training and fine-tuning are outside the release support scope. Training
code and tests in the source tree are experimental.

## Install and run

Use the [inference release](https://github.com/GeekAudio/Hackintosh-cuda/releases/latest)
on a [validated GPU](cuda/INFERENCE-COMPATIBILITY.md) with the
[NVIDIA macOS driver](https://github.com/GeekAudio/nvidia-macos-driver) already
working. Download the archive and `SHA256SUMS`, verify the archive, extract it
and run `bash ./install.sh`. Bring your own GGUF model. The
[installation guide](cuda/inference/README.md) includes the full commands,
device check and rollback.

Qwen3-8B Q4_K_M offloads all 37 layers to the RTX 3080 10 GB through
llama.cpp's CUDA backend. The tested English and Chinese prompts produced the
same output with CUDA Graphs enabled and disabled.

- [GPU and workload compatibility](cuda/INFERENCE-COMPATIBILITY.md)
- [GPU porting guide](cuda/GPU-PORTING.md) and [hardware evidence collection](cuda/GPU-EVIDENCE.md)
- [Report a GPU port, inference failure, or performance result](https://github.com/GeekAudio/Hackintosh-cuda/issues/new/choose)
- [SDK source and build guide](cuda/README.md), [API test coverage](cuda/COMPATIBILITY.md), [license](LICENSE), and [third-party notices](NOTICE)

## 简体中文

Hackintosh-cuda 用于在 Intel x86-64 macOS 上通过 NVIDIA 显卡部署本地大模型。
推理发布包包含 llama.cpp、它调用的 CUDA 兼容库和 NVK 渲染器，仅支持本地
GGUF 模型推理。模型训练和微调不在发布支持范围内，源码里的训练代码与测试仅供实验。

### 安装与运行

确认已有工作的 [NVIDIA macOS 驱动](https://github.com/GeekAudio/nvidia-macos-driver)，
并按[兼容列表](cuda/INFERENCE-COMPATIBILITY.md)核对显卡。从
[推理发布页](https://github.com/GeekAudio/Hackintosh-cuda/releases/latest)
下载压缩包和 `SHA256SUMS`，核对后解压，运行 `bash ./install.sh`，并准备自己的
GGUF 模型。[安装指南](cuda/inference/README.md)提供完整命令、显卡检查和回滚方法。

RTX 3080 10 GB 已通过 llama.cpp CUDA 后端运行 Qwen3-8B Q4_K_M，37 层全部
卸载到 GPU。已测的中英文提示在开启和关闭 CUDA Graph 时输出一致。

- [显卡与工作负载兼容列表](cuda/INFERENCE-COMPATIBILITY.md)
- [显卡移植指南](cuda/GPU-PORTING.md)与[适配资料提取](cuda/GPU-EVIDENCE.md)
- [提交显卡适配、推理故障或性能结果](https://github.com/GeekAudio/Hackintosh-cuda/issues/new/choose)
- [SDK 源码与构建指南](cuda/README.md)、[API 测试覆盖](cuda/COMPATIBILITY.md)、[项目许可](LICENSE)和[第三方声明](NOTICE)
