# Local inference compatibility

[简体中文](#简体中文)

A GPU enters the inference release once its PCI identity, NVK CUDA module
import, numerical GPU execution, and a complete model inference run have been
verified with the packaged runtime. Each row applies to the tested hardware,
OS, and driver combination.

| GPU | PCI ID | CUDA target | Status | Evidence |
| --- | --- | --- | --- | --- |
| GeForce RTX 3080 10 GB (GA102) | `10de:2206` | `sm_86` | Released | Intel x86-64 macOS 26.7.4 (`25G424`), NVK renderer revision `2b6055263594`, llama.cpp b12921, Qwen3-8B Q4_K_M, 37/37 layers on CUDA0. English and Chinese prompts match the CUDA-Graph-disabled runs. |
| GeForce RTX 4060 Ti (Ada) | `10de:2803`, `10de:2805` | `sm_89` | Kernel compatibility testing; inference is not yet validated | On the 8 GB `10de:2803` board, file and memory loads of native `vector_add` passed numerical and guard checks with system 3.0.5 and bundled NVK. A community archive of 95 PTX-retargeted cubins imported 95/95 with bundled NVK and 26/95 with system 3.0.5. These are module import counts only. Numerical execution across the library kernels and full model inference remain pending. [Kernel release](https://github.com/manmuouo/hackintosh-cuda-sm89-kernels/releases/tag/v1) · [Hardware report](https://github.com/GeekAudio/Hackintosh-cuda/issues/1#issuecomment-7410227230) |
| GeForce RTX 5080 16 GB (GB203) | `10de:2c02` | `sm_120` | Preview | A community report on macOS 26.7.1 (`25G241`) covers native `vector_add`, `gemm_ex`, and `cublaslt_matmul`. A subsequent community model inference pass was reported. The integrated ZIP uses the installed NVK renderer and awaits a package-specific model run on RTX 5080. |
| GeForce RTX 5060 8 GB (GB206) | `10de:2f06` | `sm_120` | Vector execution verified by the community | On macOS 26.7.3 (`25G342`), native `vector_add` passed with system NVK 3.0.5 and bundled NVK `f1bf426d`. Both imported 94/95 community cubins. The launcher uses the installed NVK and selects the Blackwell backend. Full-model execution with that package is pending. [Kernel evidence](GPU-EVIDENCE.md#rtx-5060-blackwell-kernel-results) |

Other boards require individual evidence. NVIDIA publishes [PCI IDs](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/main/README.md) and [compute capabilities](https://developer.nvidia.com/cuda/gpus).

| Application or workload | Support |
| --- | --- |
| llama.cpp b12921, Qwen3-8B Q4_K_M (GGUF) | Verified through the CUDA backend on the RTX 3080 10 GB. |
| Other GGUF models, quantizations and context sizes | Validate the exact configuration and available VRAM. |
| Ollama and other inference applications | Require a separately verified CUDA-enabled build and runtime integration. |

Training and fine-tuning are outside the project scope. Earlier work is
documented in the [experiment archive](experiments/README.md).

## NullMoth v3.2 renderer

On the RTX 3080 with Intel macOS 26.7.4, Hackintosh-cuda's llama.cpp b12921
backend also ran against the original NVK dylib extracted from the
[NullMoth v3.2 release](https://github.com/nullmoth/nvidia-macos-driver/releases/tag/v3.2).
The renderer SHA-256 is
`90913f3c71aebe0648bdc6c69932bd4baf64a436edb528ac2c8f87fa568d0ff2`.
The two renderers were loaded in separate processes on the same host with the
installed GeekAudio 3.0.5 driver stack. This verifies the upstream userspace
renderer with that host configuration.

- Driver API `vector_add` passed the numerical and guard checks for 1, 64,
  65, and 4099 elements with file and memory module loads.
- The v0.2.1 inference binaries put 37/37 Qwen3-8B Q4_K_M layers on CUDA0.
  The English and Chinese completions matched across both renderers and
  both CUDA Graph settings. Flash Attention was disabled by llama.cpp.
- The official dylib lacks the experimental module-global bridge used by
  the developer SDK. Its coverage here is the tested inference path.

Launch against the selected upstream dylib with the
[process-level renderer option](inference/README.md#use-the-original-nullmoth-nvk).

## 简体中文

显卡列入推理发布支持前，需使用打包后的运行环境依次验证 PCI 身份、NVK CUDA 模块导入、
GPU 数值执行和整模型推理。表中每项结论只适用于记录的硬件、系统与驱动组合。

| 显卡 | CUDA 目标 | 状态 |
| --- | --- | --- |
| RTX 3080 10 GB（`10de:2206`） | `sm_86` | 已发布。Intel macOS 26.7.4（`25G424`）、NVK 修订 `2b6055263594`，llama.cpp b12921 运行 Qwen3-8B Q4_K_M，37 层全部卸载到 CUDA0。已测中英文提示在 CUDA Graph 开关两种配置下输出一致。 |
| RTX 4060 Ti（`10de:2803`、`10de:2805`） | `sm_89` | 8 GB（`10de:2803`）使用系统 3.0.5 和包内 NVK 对原生 `vector_add` 的文件及内存加载均通过数值和边界检查。社区提供的 95 个 PTX 重定向 cubin 在包内 NVK 导入 95/95，在系统 3.0.5 导入 26/95。此计数仅测试模块导入。库内核数值和整模型推理仍待验证。[内核发布](https://github.com/manmuouo/hackintosh-cuda-sm89-kernels/releases/tag/v1) · [真机报告](https://github.com/GeekAudio/Hackintosh-cuda/issues/1#issuecomment-7410227230) |
| RTX 5080 16 GB（`10de:2c02`） | `sm_120` | 预览。社区在 macOS 26.7.1（`25G241`）上报告通过原生 `vector_add`、`gemm_ex` 和 `cublaslt_matmul`，随后反馈模型推理通过。整合 ZIP 使用系统 NVK，仍需用该 ZIP 在 RTX 5080 上复测模型推理。 |
| RTX 5060 8 GB（`10de:2f06`） | `sm_120` | 社区在 macOS 26.7.3（`25G342`）用系统 NVK 3.0.5 和包内 NVK `f1bf426d` 均通过原生 `vector_add`，各导入 94/95 个社区镜像。启动器使用系统 NVK 并选择 Blackwell 后端，候选包整模型推理待真机验证。[内核实测](GPU-EVIDENCE.md#rtx-5060-blackwell-内核实测) |

其他板卡需要各自的验证证据。查阅 NVIDIA 的
[PCI ID 列表](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/main/README.md)和
[计算能力列表](https://developer.nvidia.com/cuda/gpus)。

| 应用或工作负载 | 支持范围 |
| --- | --- |
| llama.cpp b12921、Qwen3-8B Q4_K_M（GGUF） | RTX 3080 10 GB 上已通过 CUDA 后端验证。 |
| 其他 GGUF 模型、量化及上下文长度 | 需按具体配置和可用显存验证。 |
| Ollama 及其他推理应用 | CUDA 构建和运行库集成需要单独验证。 |

项目仅推进本地模型推理，训练与微调的历史记录见
[实验归档](experiments/README.md)。

### NullMoth v3.2 原版渲染库

在 Intel macOS 26.7.4 和 RTX 3080 上，Hackintosh-cuda 的 llama.cpp b12921
后端也可使用从 [NullMoth v3.2 官方发布包](https://github.com/nullmoth/nvidia-macos-driver/releases/tag/v3.2)
解压的原版 NVK。其 SHA-256 为
`90913f3c71aebe0648bdc6c69932bd4baf64a436edb528ac2c8f87fa568d0ff2`。
同一台机器使用已安装的 GeekAudio 3.0.5 驱动组合，两个独立进程分别加载原版和随包
NVK。本次结论适用于该环境下的上游用户态渲染库。

- Driver API 的 `vector_add` 分别从文件和内存加载模块，在 1、64、65 和 4099
  元素的配置下均通过数值与边界检查。
- v0.2.1 的推理二进制将 Qwen3-8B Q4_K_M 的 37/37 层卸载到 CUDA0。两套 NVK
  在 CUDA Graph 开、关两种设置下生成的中、英文输出一致。llama.cpp 禁用了
  Flash Attention。
- 官方 dylib 缺少开发 SDK 使用的实验性模块全局变量接口。此处的验证范围是上述推理路径。

使用[进程级渲染库选项](inference/README.md#使用-nullmoth-原版-nvk)启动推理。
