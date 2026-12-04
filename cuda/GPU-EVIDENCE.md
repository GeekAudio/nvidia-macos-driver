# Collect GPU porting evidence

[简体中文](#简体中文)

Use the [porting guide](GPU-PORTING.md) for code changes and file selection.
Post a [GPU compatibility report](https://github.com/GeekAudio/Hackintosh-cuda/issues/new?template=gpu-port.yml)
with the following hardware details and the highest completed test stage.

## Record the hardware and software

```sh
sw_vers
uname -m
LC_ALL=C system_profiler SPDisplaysDataType -detailLevel mini |
    sed -n -E '/^[[:space:]]*(Chipset Model|Vendor|Device ID|Revision ID|VRAM.*):/p'
```

Add the PCI subsystem IDs if available, the NVIDIA driver and NVK renderer
revisions, and the SDK commit or release version. Paste the matching
`source_commit`, `renderer_source_revision` and `renderer_sha256` from the
package's `VERSION` file when available. Include only the GPU-related lines.
Omit display serials, user paths and credentials.

## Identify or build a kernel

Use the project's [vector_add source](kernels/vector_add.cu) as the first
execution fixture. Follow [Build a test image](GPU-PORTING.md#build-a-test-image)
to generate a native cubin. If reporting a cubin already installed by a
provider, record the package version, its relative path or release URL, target
SM, entry name, byte count and SHA-256. A cubin for one kernel tests that module
and entry. Every library kernel used by a model needs its own compatible image
or tested JIT path. Share a hash or provenance link for binaries with separate
redistribution terms.

Record these results in order. Preserve the first error and the exact command
that produced it.

| Stage | Evidence to submit |
| --- | --- |
| 1. Identify | GPU model and PCI IDs, CUDA capability, driver and NVK revisions, OS build |
| 2. Inspect | Cubin source or compiler and command, ELF target, entry, SHA-256 |
| 3. Import | `cuModuleLoad` and `cuModuleGetFunction` results for the named kernel on the target card |
| 4. Execute | Both `vector_add` file and memory runs, including CPU-reference and guard checks |
| 5. Infer | Application version, GGUF model and quantization, prompt and context, GPU layer count, output and CUDA Graph results if tested |

## RTX 4060 Ti import sample

The [community Gist](https://gist.github.com/manmuouo/db2d724ee8388f39553ff4e746636f96)
identifies an original GeekAudio NullMoth 3.0.5 package's DLSS cubin.
The 28,640-byte sample has an ELF ABI 7 physical `sm_89` target and entry
`k_conv_fp16_nhwc`. Verify those exact bytes before comparing import results.

```sh
asset="014b8832519811bd9502e06463803cfbc04aba72be93478384f7457dce3de085.sm89.cubin.b64"
base="https://gist.githubusercontent.com/manmuouo/db2d724ee8388f39553ff4e746636f96"
curl -fL "$base/raw/46745d93f115d8e0aae1b3ccf0b5a09c31a58ef0/$asset" -o "$asset"
base64 -D -i "$asset" -o test.sm_89.cubin
printf '%s  %s\n' 7aa6e48646d39f89beb5a3732d95ee002366835fb1e1b5309ad28e201c0fbf73 test.sm_89.cubin |
    shasum -a 256 -c -
cuobjdump --dump-elf test.sm_89.cubin
```

Use the original entry name for the import test. For numerical execution, use
a separately compiled `vector_add.sm_89.cubin` with the project's known
argument layout and CPU reference.

## 简体中文

收集 GPU 型号、PCI ID、系统版本、驱动、NVK 和 SDK 版本，再按表格提交
镜像检查、模块导入、数值执行和整模型推理证据。优先贴第一条报错及对应命令，
公开日志前删掉用户路径、显示器序列号和凭据。

RTX 4060 Ti 的 Gist 文件可按上面的命令解码并核对 SHA-256，使用原始入口
`k_conv_fp16_nhwc` 测试导入。数值验证使用独立编译的
`vector_add.sm_89.cubin`，按[移植指南](GPU-PORTING.md#first-hardware-test)
检查输出和边界，再用实际模型检查 GPU 卸载与结果。
