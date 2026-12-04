# Local LLM inference on Intel macOS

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

本发布仅适用于 Intel x86-64 macOS 上的本地大模型推理。使用 RTX 3080
10 GB、已启用的 NVIDIA macOS 驱动和自己的 GGUF 模型。模型训练、微调和训练
框架不在支持范围内。

在 Releases 下载 ZIP，按发布说明核对整包 SHA-256，解压后运行
`bash ./install.sh`。安装器会检查当前 CUDA 设备和实际 GPU 运算，通过后才
切换用户目录里的推理版本。运行 `llama-infer --list-devices` 可检查设备，
推理日志中的 GPU 层数可确认卸载结果。
