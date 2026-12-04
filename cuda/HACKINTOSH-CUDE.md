<p align="center">
  <img src="cuda/inference/assets/hackintosh-cuda-logo.png" width="120" alt="Hackintosh-cuda logo">
</p>

<h1 align="center">Hackintosh-cuda</h1>

<p align="center">
  <a href="#install-and-run">Install</a> · <a href="#gpu-support">GPU support</a> · <a href="#简体中文">简体中文</a>
</p>

Hackintosh-cuda runs local large language models on NVIDIA GPUs under Intel
x86-64 macOS. The inference release includes llama.cpp, the CUDA compatibility
libraries it uses, and the NVK renderer. Development is focused on local GGUF
inference, GPU compatibility, and performance. Training and fine-tuning are
outside the project scope. Earlier framework and training experiments are
documented in the [archive](cuda/experiments/README.md).

## GPU support

| GPU | PCI ID | CUDA target | Inference support |
| --- | --- | --- | --- |
| GeForce RTX 3080 10 GB | `10de:2206` | `sm_86` | Supported in the release. On x86-64 macOS 26.7.4, llama.cpp b12921 ran Qwen3-8B Q4_K_M with all 37 layers on the GPU. |
| GeForce RTX 4060 Ti | `10de:2803`, `10de:2805` | `sm_89` | The 8 GB `10de:2803` board passed native `vector_add` numerical and guard checks with system 3.0.5 and bundled NVK. A community set of 95 PTX-retargeted images imported 95/95 with bundled NVK and 26/95 with system 3.0.5. Those counts are import-only. Library kernel numerics and model inference remain pending. [Kernel release](https://github.com/manmuouo/hackintosh-cuda-sm89-kernels/releases/tag/v1) · [Hardware results](https://github.com/GeekAudio/Hackintosh-cuda/issues/1#issuecomment-7410227230) |
| GeForce RTX 5080 16 GB | `10de:2c02` | `sm_120` | Preview profile using the installed NVK renderer. The community reported native vector, matrix and model inference passes on RTX 5080. See the [compatibility details](cuda/INFERENCE-COMPATIBILITY.md). |
| GeForce RTX 5060 8 GB | `10de:2f06` | `sm_120` | Blackwell preview from v0.2.1. Community vector execution passed. Full-model testing of the package is pending. [Evidence](cuda/GPU-EVIDENCE.md#rtx-5060-blackwell-kernel-results) |

The verified application is llama.cpp. Other GGUF models, quantizations, and
context sizes require testing on the intended configuration. Ollama requires
separate CUDA backend validation. See the [compatibility details](cuda/INFERENCE-COMPATIBILITY.md).

### CUDA in System Information

An RTX 3080 system showing Metal 4 and CUDA 12.9 as the compatibility interface.

<a href="cuda/inference/assets/rtx3080-system-information.png">
  <img src="cuda/inference/assets/rtx3080-system-information.png" width="620" alt="macOS System Information showing NVIDIA GeForce RTX 3080, Metal 4, and CUDA compatibility interface 12.9">
</a>

## Install and run

Use the [stable inference release](https://github.com/GeekAudio/Hackintosh-cuda/releases/latest)
for RTX 3080, or the [combined RTX 3080, RTX 5080, and RTX 5060 preview](https://github.com/GeekAudio/Hackintosh-cuda/releases/tag/v0.2.1)
with the
[NVIDIA macOS driver](https://github.com/GeekAudio/nvidia-macos-driver) already
working. Download the release ZIP, check the SHA-256 in the release notes,
extract it and run `bash ./install.sh`. Bring your own GGUF model. The
[installation guide](cuda/inference/README.md) includes the full commands,
device check and rollback.

- [GPU porting guide](cuda/GPU-PORTING.md) and [hardware evidence collection](cuda/GPU-EVIDENCE.md)
- [Report a GPU port, inference failure, or performance result](https://github.com/GeekAudio/Hackintosh-cuda/issues/new/choose)
- [SDK source and build guide](cuda/README.md), [API test coverage](cuda/COMPATIBILITY.md), [license](LICENSE), and [third-party notices](NOTICE)

## 简体中文

Hackintosh-cuda 用于在 Intel x86-64 macOS 上通过 NVIDIA 显卡部署本地大模型。
推理发布包包含 llama.cpp、它调用的 CUDA 兼容库和 NVK 渲染器。开发仅推进本地
GGUF 模型推理、显卡兼容和推理性能。项目不做模型训练和微调适配，
历史框架及训练实验见[实验归档](cuda/experiments/README.md)。

### 显卡支持

| 显卡 | PCI ID | CUDA 目标 | 推理支持 |
| --- | --- | --- | --- |
| GeForce RTX 3080 10 GB | `10de:2206` | `sm_86` | 正式支持。x86-64 macOS 26.7.4 上，llama.cpp b12921 运行 Qwen3-8B Q4_K_M，37 层全部卸载到 GPU。 |
| GeForce RTX 4060 Ti | `10de:2803`、`10de:2805` | `sm_89` | 8 GB（`10de:2803`）使用系统 3.0.5 和包内 NVK 均通过原生 `vector_add` 数值及边界检查。社区提供的 95 个 PTX 重定向镜像在包内 NVK 导入 95/95，在系统 3.0.5 导入 26/95。计数仅代表模块导入，尚无全部库内核数值测试或整模型推理验证。[内核发布](https://github.com/manmuouo/hackintosh-cuda-sm89-kernels/releases/tag/v1) · [真机结果](https://github.com/GeekAudio/Hackintosh-cuda/issues/1#issuecomment-7410227230) |
| GeForce RTX 5080 16 GB | `10de:2c02` | `sm_120` | 预览支持，使用已安装驱动的 NVK 渲染器。社区报告通过原生向量、矩阵和模型推理测试。见[兼容详情](cuda/INFERENCE-COMPATIBILITY.md#简体中文)。 |
| GeForce RTX 5060 8 GB | `10de:2f06` | `sm_120` | v0.2.1 提供 Blackwell 预览支持。社区真机向量测试已通过，整模型推理待验证。[测试记录](cuda/GPU-EVIDENCE.md#rtx-5060-blackwell-内核实测) |

已验证的应用为 llama.cpp。其他 GGUF 模型、量化格式和上下文长度需按配置验证，
Ollama 需要单独验证 CUDA 后端。详见[兼容性说明](cuda/INFERENCE-COMPATIBILITY.md)。

RTX 3080 的[系统信息截图](#cuda-in-system-information)显示 Metal 4 和 CUDA 12.9（兼容接口）。

### 安装与运行

确认已有工作的 [NVIDIA macOS 驱动](https://github.com/GeekAudio/nvidia-macos-driver)，
并按[显卡支持表](#显卡支持)核对显卡。RTX 3080 可选
[稳定版](https://github.com/GeekAudio/Hackintosh-cuda/releases/latest)或
[RTX 3080、RTX 5080 与 RTX 5060 整合预览版](https://github.com/GeekAudio/Hackintosh-cuda/releases/tag/v0.2.1)，
RTX 5080 和 RTX 5060 请选择整合预览版。下载 ZIP，核对发布说明中的 SHA-256，再解压并运行
包内的 `bash ./install.sh`。准备自己的
GGUF 模型。[安装指南](cuda/inference/README.md)提供完整命令、显卡检查和回滚方法。

- [显卡移植指南](cuda/GPU-PORTING.md)与[适配资料提取](cuda/GPU-EVIDENCE.md)
- [提交显卡适配、推理故障或性能结果](https://github.com/GeekAudio/Hackintosh-cuda/issues/new/choose)
- [SDK 源码与构建指南](cuda/README.zh-CN.md)、[API 测试覆盖](cuda/COMPATIBILITY.zh-CN.md)、[项目许可](LICENSE)和[第三方声明](NOTICE)
