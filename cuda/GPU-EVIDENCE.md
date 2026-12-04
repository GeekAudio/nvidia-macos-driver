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

The [inference ZIP](https://github.com/GeekAudio/Hackintosh-cuda/releases/latest)
includes `tools/extract-cubin.py`. Extract the ZIP and run the commands below
from that directory. The script requires Python 3 and reads standalone cubins or Base64 downloads. It
reports the physical SM, ELF ABI, size, hash and named executable sections.
Pass an output path to copy the selected bytes. A directory can contain
several matches, so select an individual file or filter by entry and hash.

```sh
python3 tools/extract-cubin.py /Library/NullMoth/dlss/kernels --sm sm_89
python3 tools/extract-cubin.py /Library/NullMoth/dlss/kernels --sm sm_89 \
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
python3 tools/extract-cubin.py "$asset" --sm sm_89 --entry k_conv_fp16_nhwc \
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
linker fixture accepted both native Ada samples. The
[community A/B test](https://github.com/GeekAudio/Hackintosh-cuda/issues/1#issuecomment-7409338540)
confirmed module import and entry resolution on an RTX 4060 Ti 8 GB (`10de:2803`).
With the installed 3.0.5 renderer, `vector_add` passed and the Gist sample
failed at `vkCreateCuModuleNVX`. With the bundled renderer (`f1bf426d`), both passed.
A [follow-up run](https://github.com/GeekAudio/Hackintosh-cuda/issues/1#issuecomment-7409619281)
explicitly selected the bundled NVK renderer. Both file and memory loads of
`vector_add` passed numerical and guard checks for 1, 64, 65, and 4099 elements.
The [explicit system-renderer retest](https://github.com/GeekAudio/Hackintosh-cuda/issues/1#issuecomment-7409801826) confirmed the loaded dylib path and repeated those passes on 3.0.5. Model inference remains to be tested on that card.

### Community `sm_89` image set

The [community v1 release](https://github.com/manmuouo/hackintosh-cuda-sm89-kernels/releases/tag/v1)
contains 95 cubins generated by retargeting the repository's checked-in PTX.
On the RTX 4060 Ti, the contributor reports module import results of 95/95
with renderer `f1bf426d` and 26/95 with installed GeekAudio 3.0.5. These
counts cover `cuModuleLoad` only. Per-kernel numerical validation of this set
and model inference remain pending. The earlier `vector_add` checks used a
separate native cubin. [Community report](https://github.com/GeekAudio/Hackintosh-cuda/issues/1#issuecomment-7410227230) · [Vector retest](https://github.com/GeekAudio/Hackintosh-cuda/issues/1#issuecomment-7409801826)

Rebuilding those PTX inputs from the current SDK reproduced 93 hashes. The
current batch-normalization and FFT sources contain additional entry points.
Keep these two images paired with the source revision that produced them.

Extract the inference archive to a separate directory and set the renderer
path for the test process. A card in the compatibility test stage can use
this procedure without installing the inference package or changing the
system renderer. Record the hash and import results using each renderer. For
the system-renderer control, explicitly point `CUDA_VK_ICD_LIBRARY` to
`/Library/GPUBundles/nvmtl/libvulkan_nouveau.dylib`. An unpacked SDK with a
bundled renderer uses it by default.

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

## RTX 5060 Blackwell kernel results

The community tested a GeForce RTX 5060 8 GB (GB206, `10de:2f06`) on macOS
26.7.3 (`25G342`) with the PCI mapping for capability 12.0. Native `vector_add`
passed 12 numerical and guard checks across Driver and Runtime loading paths
with system NVK 3.0.5 and bundled NVK `f1bf426d`.

The evidence contains 95 native ELF ABI 8 `sm_120` cubins. The reported import
count was 94/95 on each renderer. Both rejected `generic_address_spaces` at the
`read_local` entry. The supplied vector and two cuBLASLt GEMM images match the
current Blackwell package byte for byte. Verify matrix numerics and execute a
model with the native Blackwell llama.cpp backend to complete acceptance.

## 简体中文

按[显卡移植指南](GPU-PORTING.md#简体中文)确定推理适配要改的代码和需要检查的文件。
提交[显卡兼容报告](https://github.com/GeekAudio/Hackintosh-cuda/issues/new?template=gpu-port.yml)
时，附上下面的硬件信息，并标明测试已通过的最高阶段。

### 记录硬件和软件

```sh
sw_vers
uname -m
LC_ALL=C system_profiler SPDisplaysDataType -detailLevel mini |
    sed -n -E '/^[[:space:]]*(Chipset Model|Vendor|Device ID|Revision ID|VRAM.*):/p'
```

补充 PCI 子系统 ID（如果能取得）、NVIDIA 驱动和 NVK 渲染器版本，以及 SDK 提交或发行版本。
若包内有 `VERSION`，附上 `source_commit`、`renderer_source_revision` 和
`renderer_sha256`。只保留与显卡相关的信息，提交前移除显示器序列号、用户目录和凭据。

### 确认或构建内核镜像

[推理 ZIP](https://github.com/GeekAudio/Hackintosh-cuda/releases/latest)内有
`tools/extract-cubin.py`。解压后从包目录运行以下命令。脚本需要 Python 3，
可以读取独立 cubin 或 Base64 下载文件，并输出物理 SM、ELF ABI、大小、哈希及带名称的
可执行段。指定输出路径可复制选中的镜像。一个目录可能有多个匹配项，可以直接指定文件，
或用入口名和哈希筛选。

```sh
python3 tools/extract-cubin.py /Library/NullMoth/dlss/kernels --sm sm_89
python3 tools/extract-cubin.py /Library/NullMoth/dlss/kernels --sm sm_89 \
    --entry k_conv_fp16_nhwc \
    --sha256 7aa6e48646d39f89beb5a3732d95ee002366835fb1e1b5309ad28e201c0fbf73 \
    -o test.sm_89.cubin
```

首个执行测试使用仓库的 [vector_add 源码](kernels/vector_add.cu)，按
[构建测试镜像](GPU-PORTING.md#构建测试镜像)生成原生 cubin。若报告驱动包已安装的镜像，
记录包版本、相对路径或发行链接、目标 SM、入口名、字节数和 SHA-256。
一个 cubin 只能验证它对应的模块和入口。模型使用的每个库内核都需要兼容镜像或经过测试的
JIT 路径。若二进制受单独的再分发条款约束，可提交哈希或来源链接。

按顺序记录结果，同时保留第一条错误及触发它的完整命令。

| 阶段 | 提交证据 |
| --- | --- |
| 1. 识别 | GPU 型号、PCI ID、CUDA 计算能力、驱动及 NVK 版本、系统构建号 |
| 2. 检查 | Cubin 来源，或编译器与命令，另附 ELF 目标、入口和 SHA-256 |
| 3. 导入 | 在目标卡上对指定内核调用 `cuModuleLoad` 和 `cuModuleGetFunction` 的结果 |
| 4. 执行 | `vector_add` 从文件和内存加载的结果，包含 CPU 对照及边界检查 |
| 5. 推理 | 应用版本、GGUF 模型与量化、提示及上下文、GPU 层数、输出及实测的 CUDA Graph 结果 |

### RTX 4060 Ti 导入样本

[社区 Gist](https://gist.github.com/manmuouo/db2d724ee8388f39553ff4e746636f96)
提供来自 GeekAudio NullMoth 3.0.5 安装包的原始 DLSS cubin。样本为 28,640 字节，
ELF ABI 7，物理目标为 `sm_89`，入口为 `k_conv_fp16_nhwc`。
比较导入结果前先核对原始字节及哈希。

```sh
asset="014b8832519811bd9502e06463803cfbc04aba72be93478384f7457dce3de085.sm89.cubin.b64"
base="https://gist.githubusercontent.com/manmuouo/db2d724ee8388f39553ff4e746636f96"
curl -fL "$base/raw/46745d93f115d8e0aae1b3ccf0b5a09c31a58ef0/$asset" -o "$asset"
python3 tools/extract-cubin.py "$asset" --sm sm_89 --entry k_conv_fp16_nhwc \
    --sha256 7aa6e48646d39f89beb5a3732d95ee002366835fb1e1b5309ad28e201c0fbf73 \
    -o test.sm_89.cubin
```

导入测试使用原始入口名。数值执行使用
[`vector_add.sm_89.cubin`](kernels/vector_add.sm_89.cubin)，它以
`kernels/vector_add.cu` 为输入，由 NVRTC 12.9.86 使用 `--gpu-architecture=sm_89` 编译。
SHA-256 为 `5d4d5d648b75a859ad0d8346c7c98749d8e230a464fab1fe077b8604a27d0d01`。

#### 使用包内渲染器复测 Issue #1

[Issue #1](https://github.com/GeekAudio/Hackintosh-cuda/issues/1) 报告 GeekAudio 3.0.5
系统渲染器返回 `VK_ERROR_INITIALIZATION_FAILED`。两份公开的 3.0.5 GeekAudio 包
均附带报告中哈希为
`3e9b18a02908c1c0a15a6753506a11c6f717558a0199c18ac6effc0e14f7b0c8`
的渲染器。Gist 镜像的物理目标是 89。旧解析器在这种 ELF 布局下读取的是虚拟目标字节，
得到 75，这可以解释架构检查为何拒绝该镜像。推理包内 NVK 按 ELF ABI 解析物理目标。
两个 Ada 样本都通过了主机侧加载器检查和链接器测试。
[社区真机 A/B 测试](https://github.com/GeekAudio/Hackintosh-cuda/issues/1#issuecomment-7409338540)
还确认了 RTX 4060 Ti 8 GB（`10de:2803`）的模块导入和入口解析。系统 3.0.5
渲染器可导入 `vector_add`，Gist 样本在 `vkCreateCuModuleNVX` 失败。
包内 NVK（`f1bf426d`）两个样本都通过。
[后续执行测试](https://github.com/GeekAudio/Hackintosh-cuda/issues/1#issuecomment-7409619281)
明确指定了包内 NVK，两种加载方式均通过 `vector_add` 的 1、64、65、4099 元素数值与边界检查。
[系统渲染器复测](https://github.com/GeekAudio/Hackintosh-cuda/issues/1#issuecomment-7409801826)确认了实际加载路径，3.0.5 也通过了上述检查。整模型推理仍待验证。

### 社区 `sm_89` 镜像集

[社区 v1 发布](https://github.com/manmuouo/hackintosh-cuda-sm89-kernels/releases/tag/v1)
包含从仓库 PTX 重定向生成的 95 个 cubin。贡献者报告称，这些镜像在 RTX 4060 Ti
上使用包内渲染器 `f1bf426d` 模块导入 95/95，使用 GeekAudio 3.0.5 导入 26/95。
该计数只覆盖 `cuModuleLoad`。这批镜像的逐内核数值测试和整模型推理仍待验证。
此前的 `vector_add` 数值检查使用了另一份原生 cubin。[社区报告](https://github.com/GeekAudio/Hackintosh-cuda/issues/1#issuecomment-7410227230) · [向量复测](https://github.com/GeekAudio/Hackintosh-cuda/issues/1#issuecomment-7409801826)

使用当前 SDK 的 PTX 重建后，93 个镜像的哈希一致。当前 BatchNorm 和 FFT 源码包含额外
入口，这两个镜像需与生成它们的源码版本配套使用。

将推理包解压到单独目录，在测试进程中指定渲染器路径。尚在兼容验证阶段的显卡可以直接运行
这些命令，无需安装推理包或替换系统渲染器。分别记录每个渲染器的哈希和导入结果。
做系统渲染器对照时，应将 `CUDA_VK_ICD_LIBRARY` 明确指向
`/Library/GPUBundles/nvmtl/libvulkan_nouveau.dylib`。
随包提供渲染器时，解压后的 SDK 默认会使用包内渲染器。

```sh
make -C cuda build/vector_add build/cubin_elf_test
cuda/build/cubin_elf_test test.sm_89.cubin

renderer='/path/to/extracted-inference/renderer/libvulkan_nouveau.dylib'
shasum -a 256 "$renderer"
CUDA_VK_ICD_LIBRARY="$renderer" cuda/build/vector_add --probe
CUDA_VK_ICD_LIBRARY="$renderer" cuda/build/vector_add --import-only test.sm_89.cubin k_conv_fp16_nhwc
CUDA_VK_ICD_LIBRARY="$renderer" cuda/build/vector_add --import-only cuda/kernels/vector_add.sm_89.cubin vector_add
```

探针预期显示 CUDA 计算能力 8.9。导入测试只创建模块并通过 NVK 解析指定内核，
不启动内核。确认导入通过且可以做 GPU 执行测试后，继续用同一个渲染器运行下面两条命令，
核对已知计算结果和边界保护区。

```sh
CUDA_VK_ICD_LIBRARY="$renderer" cuda/build/vector_add cuda/kernels/vector_add.sm_89.cubin
CUDA_VK_ICD_LIBRARY="$renderer" cuda/build/vector_add --memory cuda/kernels/vector_add.sm_89.cubin
```

### RTX 5060 Blackwell 内核实测

社区使用 RTX 5060 8 GB（GB206，`10de:2f06`）和 macOS 26.7.3（`25G342`）验证
计算能力 12.0 的设备映射。系统 NVK 3.0.5 与包内 NVK `f1bf426d` 均通过
原生 `vector_add` 的 12 项数值及边界测试，覆盖 Driver 和 Runtime 加载。

附件包含 95 个 ELF ABI 8 的原生 `sm_120` 镜像。两套渲染器均导入 94/95，
唯一失败的是 `generic_address_spaces` 的 `read_local` 入口。附件中的向量镜像与
两个 cuBLASLt GEMM 镜像均与现有 Blackwell 包逐字节一致。完成推理验收还需验证
矩阵数值，并通过原生 Blackwell llama.cpp 后端运行整模型。
