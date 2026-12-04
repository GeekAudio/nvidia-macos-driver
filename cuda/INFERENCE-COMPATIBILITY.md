# Local inference compatibility

[简体中文](#简体中文)

A GPU enters the inference release once its PCI identity, NVK CUDA module
import, numerical GPU execution, and a complete model inference run have been
verified with the packaged runtime. Each row applies to the tested hardware,
OS, and driver combination.

| GPU | PCI ID | CUDA target | Status | Evidence |
| --- | --- | --- | --- | --- |
| GeForce RTX 3080 10 GB (GA102) | `10de:2206` | `sm_86` | Released | Intel x86-64 macOS 26.7.4 (`25G424`), NVK renderer revision `2b6055263594`, llama.cpp b12921, Qwen3-8B Q4_K_M, 37/37 layers on CUDA0. English and Chinese prompts match the CUDA-Graph-disabled runs. |
| GeForce RTX 4060 Ti (Ada) | `10de:2803`, `10de:2805` | `sm_89` | Community validation required | NVK import failed on the GeekAudio 3.0.5 system renderer in [Issue #1](https://github.com/GeekAudio/Hackintosh-cuda/issues/1). The development SDK maps these PCI IDs. The Gist and vector-add cubins passed offline inspection and the updated NVK linker fixture. [RTX 4060 Ti retest](GPU-EVIDENCE.md#recheck-issue-1-with-the-bundled-renderer) |

Other boards require individual evidence. NVIDIA publishes [PCI IDs](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/main/README.md) and [compute capabilities](https://developer.nvidia.com/cuda/gpus).

| Application or workload | Support |
| --- | --- |
| llama.cpp b12921, Qwen3-8B Q4_K_M (GGUF) | Verified through the CUDA backend on the RTX 3080 10 GB. |
| Other GGUF models, quantizations and context sizes | Validate the exact configuration and available VRAM. |
| Ollama and other inference applications | Require a separately verified CUDA-enabled build and runtime integration. |

Training and fine-tuning are outside the project scope. Earlier work is
documented in the [experiment archive](experiments/README.md).

## 简体中文

| 显卡 | CUDA 目标 | 状态 |
| --- | --- | --- |
| RTX 3080 10 GB（`10de:2206`） | `sm_86` | 已发布。Intel macOS 26.7.4 上，llama.cpp b12921 运行 Qwen3-8B Q4_K_M，37 层全部卸载到 GPU。已测中英文提示在 CUDA Graph 开关两种配置下输出一致。 |
| RTX 4060 Ti（`10de:2803`、`10de:2805`） | `sm_89` | 开发版 SDK 已加入 PCI 识别和原生 cubin 加载入口。已核对社区样本的哈希、ELF 架构和入口。还需真机验证 NVK 导入、数值执行和整模型卸载。 |

其他显卡、模型、量化格式及上下文长度按实际配置验证。Ollama 等应用需要单独
验证其 CUDA 构建和运行库。项目仅推进本地模型推理，训练与微调的历史记录见
[实验归档](experiments/README.md)。
