# Collect GPU porting evidence

[简体中文](#简体中文)

Use the [porting guide](GPU-PORTING.md) for inference-related GPU changes and
file selection.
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

The release provides [`extract-cubin.py`](https://github.com/GeekAudio/Hackintosh-cuda/releases/download/v0.1.0/extract-cubin.py)
and its [SHA-256 file](https://github.com/GeekAudio/Hackintosh-cuda/releases/download/v0.1.0/extract-cubin.py.sha256).
It requires Python 3 and reads standalone cubins or Base64 downloads. It
reports the physical SM, ELF ABI, size, hash and named executable sections.
Pass an output path to copy the selected bytes. A directory can contain
several matches, so select an individual file or filter by entry and hash.

```sh
shasum -a 256 -c extract-cubin.py.sha256
python3 extract-cubin.py /Library/NullMoth/dlss/kernels --sm sm_89
python3 extract-cubin.py /Library/NullMoth/dlss/kernels --sm sm_89 \
    --entry k_conv_fp16_nhwc \
    --sha256 7aa6e48646d39f89beb5a3732d95ee002366835fb1e1b5309ad28e201c0fbf73 \
    -o test.sm_89.cubin
```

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
python3 extract-cubin.py "$asset" --sm sm_89 --entry k_conv_fp16_nhwc \
    --sha256 7aa6e48646d39f89beb5a3732d95ee002366835fb1e1b5309ad28e201c0fbf73 \
    -o test.sm_89.cubin
```

Use the original entry name for the import test. For numerical execution, use
[`vector_add.sm_89.cubin`](kernels/vector_add.sm_89.cubin), built from
`kernels/vector_add.cu` with NVRTC 12.9.86 and `--gpu-architecture=sm_89`.
Its SHA-256 is `5d4d5d648b75a859ad0d8346c7c98749d8e230a464fab1fe077b8604a27d0d01`.

### Recheck Issue #1 with the bundled renderer

[Issue #1](https://github.com/GeekAudio/Hackintosh-cuda/issues/1) reports
`VK_ERROR_INITIALIZATION_FAILED` with the GeekAudio 3.0.5 system renderer.
Both public 3.0.5 GeekAudio revisions ship the reported renderer hash
`3e9b18a02908c1c0a15a6753506a11c6f717558a0199c18ac6effc0e14f7b0c8`.
The Gist image's physical target is 89. The older reader uses the virtual-SM
byte for this ELF layout and reads 75, which can account for the architecture
check rejecting this image. The inference archive's NVK renderer uses the
ELF ABI to decode the physical target. Its host-side loader inspection and
linker fixture accepted both native Ada samples. Hardware validation is open.

Extract the inference archive to a separate directory and set the renderer
path for the test process. A card in the compatibility test stage can use
this procedure without installing the inference package or changing the
system renderer. Record the hash and import results using each renderer.

```sh
make -C cuda build/vector_add build/cubin_elf_test
cuda/build/cubin_elf_test test.sm_89.cubin

renderer='/path/to/extracted-inference/renderer/libvulkan_nouveau.dylib'
shasum -a 256 "$renderer"
CUDA_VK_ICD_LIBRARY="$renderer" cuda/build/vector_add --probe
CUDA_VK_ICD_LIBRARY="$renderer" cuda/build/vector_add --import-only test.sm_89.cubin k_conv_fp16_nhwc
CUDA_VK_ICD_LIBRARY="$renderer" cuda/build/vector_add --import-only cuda/kernels/vector_add.sm_89.cubin vector_add
```

The probe should report CUDA capability 8.9. The import check creates the
module and resolves the named kernel with NVK without launching it. Once
import passes and GPU execution testing is available, use that same renderer
with both commands below. They check known results and guard regions.

```sh
CUDA_VK_ICD_LIBRARY="$renderer" cuda/build/vector_add cuda/kernels/vector_add.sm_89.cubin
CUDA_VK_ICD_LIBRARY="$renderer" cuda/build/vector_add --memory cuda/kernels/vector_add.sm_89.cubin
```

## 简体中文

收集 GPU 型号、PCI ID、系统版本、驱动、NVK 和 SDK 版本，再按表格提交
镜像检查、模块导入、数值执行和整模型推理证据。优先贴第一条报错及对应命令，
公开日志前删掉用户路径、显示器序列号和凭据。

Release 里的 `extract-cubin.py` 支持从本地 DLSS 缓存选择镜像，也能解码
RTX 4060 Ti 的 Gist 文件，核对 ELF 物理目标、入口和 SHA-256。
Issue #1 的 3.0.5 系统渲染器会把社区样本的虚拟目标 75 当成物理目标，包内
NVK 已按 ELF ABI 解码。解压推理包后可以用上面的命令单独指定包内 NVK，
先只测社区样本和项目自带 `vector_add.sm_89.cubin` 的导入。真机导入通过后，
再核对数值、检查显存边界并运行模型。
