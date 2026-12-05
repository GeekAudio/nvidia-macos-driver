# Local LLM inference on Intel macOS

[简体中文](#简体中文)

This package runs local GGUF models through the llama.cpp CUDA backend and
NVK on Intel x86-64 macOS. The installer and launcher select a backend and
kernel set for the detected GPU. The RTX 3080 10 GB uses bundled NVK. The
Blackwell `sm_120` profile uses the NVK renderer provided by the installed
driver. See the [NVIDIA macOS driver](https://github.com/GeekAudio/nvidia-macos-driver)
and the [GPU and workload compatibility list](https://github.com/GeekAudio/Hackintosh-cuda/blob/main/cuda/INFERENCE-COMPATIBILITY.md)
for hardware and validation details.

Use this release for inference. Model training, fine-tuning and training
frameworks are outside its support scope. Bring your own GGUF model.

## Install and run

Download the `Hackintosh-cuda-vX.Y.Z.zip` shown on the GitHub release page.
Compare its SHA-256 with the value in the release notes. In the download
directory, use the actual version in the following commands.

```sh
release='Hackintosh-cuda-vX.Y.Z'
shasum -a 256 "$release.zip"
unzip "$release.zip"
cd "$release"
bash ./install.sh
```

The installer checks package integrity, detects the CUDA target, and runs
a vector test on that GPU.
It installs a version under your Library directory and activates it after
validation. The NVIDIA driver and OpenCore require separate installation.

```sh
runner="$HOME/Library/Application Support/GeekAudio/Hackintosh-cuda-Inference/current/llama-infer"
"$runner" --list-devices
"$runner" -m "/path/to/Qwen3-8B-Q4_K_M.gguf" -ngl 37 -t 4 -c 256 -b 1 -ub 1 \
    --temp 0 --no-conversation -n 20 -p 'The capital of France is'
```

Look for `CUDA0` and the GPU layer-offload count. To recheck the active release,
run `bash ./install.sh --check`. To activate a previously installed version,
run `bash ./install.sh --rollback vX.Y.Z` with its actual version. The ZIP
contains the installer, the payload's checksum manifest, and
`tools/extract-cubin.py` for GPU compatibility diagnostics.

## Use the original NullMoth NVK

Set `CUDA_VK_ICD_LIBRARY` when calling `llama-infer` to use a specific NVK
dylib for device detection and inference. Pass the absolute path to the
installed renderer or to the dylib extracted from the upstream release.
Use a launcher that supports this override.

```sh
renderer=/Library/GPUBundles/nvmtl/libvulkan_nouveau.dylib
CUDA_VK_ICD_LIBRARY="$renderer" "$runner" --list-devices
CUDA_VK_ICD_LIBRARY="$renderer" "$runner" -m "/path/to/Qwen3-8B-Q4_K_M.gguf" \
    -ngl 37 -t 4 -c 256 -b 1 -ub 1 --temp 0 --no-conversation -n 20 \
    -p 'The capital of France is'
```

See the RTX 3080 comparison using the official NullMoth v3.2 renderer.
[Compatibility results](https://github.com/GeekAudio/Hackintosh-cuda/blob/main/cuda/INFERENCE-COMPATIBILITY.md#nullmoth-v32-renderer)

## 简体中文

本包在 Intel x86-64 macOS 上通过 llama.cpp CUDA 后端和 NVK 运行本地 GGUF
模型。安装器和启动器会根据检测到的 GPU 选择后端与内核。RTX 3080 10 GB 使用包内
NVK，Blackwell `sm_120` 配置使用当前显卡驱动提供的系统 NVK。板卡与验收详情见
[NVIDIA macOS 驱动](https://github.com/GeekAudio/nvidia-macos-driver)和
[显卡与工作负载兼容列表](https://github.com/GeekAudio/Hackintosh-cuda/blob/main/cuda/INFERENCE-COMPATIBILITY.md#简体中文)。
请自行准备 GGUF 模型。模型训练、微调和训练框架不在支持范围内。

### 安装与运行

从 GitHub Release 下载 `Hackintosh-cuda-vX.Y.Z.zip`，将文件的 SHA-256 与发布说明中
的值核对。在下载目录运行下面的命令，并将 `vX.Y.Z` 替换为实际版本。

```sh
release='Hackintosh-cuda-vX.Y.Z'
shasum -a 256 "$release.zip"
unzip "$release.zip"
cd "$release"
bash ./install.sh
```

安装器会校验包内文件、检测 CUDA 目标并在选中的显卡上运行向量测试。它将对应版本安装到用户的
Library 目录，验证通过后再激活。NVIDIA 驱动和 OpenCore 需单独安装。

```sh
runner="$HOME/Library/Application Support/GeekAudio/Hackintosh-cuda-Inference/current/llama-infer"
"$runner" --list-devices
"$runner" -m "/path/to/Qwen3-8B-Q4_K_M.gguf" -ngl 37 -t 4 -c 256 -b 1 -ub 1 \
    --temp 0 --no-conversation -n 20 -p 'The capital of France is'
```

查看日志中的 `CUDA0` 和 GPU 卸载层数。用 `bash ./install.sh --check` 可以复查当前版本，
用 `bash ./install.sh --rollback vX.Y.Z` 可以激活已安装的旧版本，需填写实际版本号。
ZIP 包内包含安装脚本、文件校验清单和用于显卡兼容检查的 `tools/extract-cubin.py`。

### 使用 NullMoth 原版 NVK

运行支持此选项的 `llama-infer` 时，设置 `CUDA_VK_ICD_LIBRARY`，让显卡探测和
推理使用同一套 NVK。填写系统已安装的渲染库绝对路径，或填写从官方发布包解压出的
dylib 绝对路径。使用[上方命令](#use-the-original-nullmoth-nvk)执行设备检查和推理。
RTX 3080 上的 NullMoth v3.2 原版 NVK 对照结果见
[兼容列表](https://github.com/GeekAudio/Hackintosh-cuda/blob/main/cuda/INFERENCE-COMPATIBILITY.md#nullmoth-v32-原版渲染库)。
