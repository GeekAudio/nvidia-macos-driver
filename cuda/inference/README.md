# Local LLM inference on Intel macOS

[简体中文](#简体中文)

This release runs local GGUF models through the llama.cpp CUDA backend and
the NVK renderer. It targets an Intel x86-64 Mac with a working
[NVIDIA macOS driver](https://github.com/GeekAudio/nvidia-macos-driver)
and an RTX 3080 10 GB. See the
[GPU and workload compatibility list](https://github.com/GeekAudio/Hackintosh-cuda/blob/main/cuda/INFERENCE-COMPATIBILITY.md).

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

The installer checks the packaged files, CUDA device, and a GPU vector test.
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

## 简体中文

本发布面向 Intel x86-64 macOS，通过 llama.cpp CUDA 后端和 NVK 渲染器运行本地
GGUF 模型。已验证的环境为具有可用
[NVIDIA macOS 驱动](https://github.com/GeekAudio/nvidia-macos-driver)的 RTX 3080 10 GB。
更多信息见[显卡与工作负载兼容列表](https://github.com/GeekAudio/Hackintosh-cuda/blob/main/cuda/INFERENCE-COMPATIBILITY.md#简体中文)。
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

安装器会核对包内文件、验证 CUDA 设备并运行 GPU 向量测试。它将对应版本安装到用户的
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
