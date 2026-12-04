<a id="vector_add-sm_86-kernel-fixture"></a>
# vector_add sm_86 内核测试镜像

[English](README.md)

本目录为 CUDA Driver API 原型提供了一个小内核

```c
extern "C" __global__ void vector_add(
    const unsigned *a, const unsigned *b, unsigned *out, unsigned n);
```

它使用一维网格，每块带 64 线程。 线索 `i` 只在 `i < n` 时写`out[i] = a[i] + b[i]`。 使用 `ceil(n / 64)` 区块；跳过 `n == 0` 的启动，因为 CUDA 拒绝一个零尺寸的网格。

<a id="local-rebuild-with-the-cuda-toolkit"></a>
## 利用CUDA工具包进行本地重建

从仓库根目录，使用一个支持 Ampere 的 Linux CUDA 工具包，从可读 CUDA C 来源重建

```sh
OUTPUT_DIR=$(mktemp -d)
nvcc -O2 -arch=sm_86 --cubin cuda/kernels/vector_add.cu -o "$OUTPUT_DIR/vector_add.nvcc.cubin"
```

或者直接组装已检查的 PTX :

```sh
OUTPUT_DIR=$(mktemp -d)
ptxas -arch=sm_86 -o "$OUTPUT_DIR/vector_add.ptxas.cubin" cuda/kernels/vector_add.ptx
```

这些是标准源重建。 编译器版本可能会产生不同的 cuban 字节，所以它们的产出不会匹配检查的固定摘要。

<a id="checked-in-fixture-provenance"></a>
## 检查固定来源

`vector_add.sm_86.cubin` 是一个 2,984-byte NVIDIA CUDA ELF 入帐时生成的 cubin `vector_add.ptx` 使用时 NVIDIA nvJitLink 12.9.86 和 `-arch=sm_86` 。 PTX `.target` 也属于 `sm_86` ,它编码在 CUBIN 中 ELF `e_flags` 下使用 NVK 结构选择。 `.cu` 文件是可读的等同物；它不是用于设置此固定点的直接输入。 PTX 源代码是为此内核撰写的，并被 nvJitLink ;不是从 `.cu` 以 nvcc 或 NVRTC .

SHA - 256 值

- Cubin 固态：`a336cfd476527d3cbf2b34941a4528c20f1a5c28257c36062e6f10bb6998256e`
- PTX 输入：`6592b1025383c3aada3d247c99ba630f5b8fb9bbc2618babf7bf3a88f9e5c667`
- CUDA C 参考：`7c519a637dc3b890f7b8a75665e8f655cd7ff5e655efa71032c370b6c97c928b`

`vector_add.clang.ptx`是Clang/LLVM 21.1.8. 生成的`vector_add.cu`设备图象，它有PTX 7.1和`.target sm_86`版本；它没有用来建造上面的NVIDIA cubin。 PTX 编译使用了Clang在 CUDA 中的内置变量声明，因此不需要 CUDA 工具包头文件或 `libdevice`。

使用登记 NVPTX 后端的 Clang CUDA 前端和 `llc`, 从仓库根中重新生成

```sh
OUTPUT_DIR=$(mktemp -d)
CLANG=/path/to/llvm/bin/clang LLC=/path/to/llvm/bin/llc \
  ./cuda/kernels/compile-cu-sm86-ptx.sh \
  cuda/kernels/vector_add.cu "$OUTPUT_DIR/vector_add.clang.ptx"
```

此程序仅汇编设备代码。 它不提供完整的 CUDA 头文件覆盖、 NVRTC、 `ptxas`、 cubin 或主机可执行文件。 生成的 PTX 测试用例 SHA - 256 是 `4c2b8926166d29acd648e3cc6ea9bff06a26d94edc2c400baec8db0fb80474e6`。

`vector_add.sm_86.nvfatbin`是NVIDIA nvFatbin 12.9.82号单项3,080-byte容器，与装有`nvFatbinAddCubin("86", "vector_add")`和压缩功能的填充库单列在一起。它包含一个ELF条目：2, sm_86、80-byte 输入头文件、2,984-byte有效载荷、压缩尺寸为零、旗帜为`0x15`。共享的fatbinbin 采集器提取了一个字面相同的孵化器。它的 SHA - 256是 `343cbe0dbc4ce0e84d7cad4952cc3cf20882d16915feb4410c56a1cd678b096a`。Linux 官方的制成轮没有捆绑；SHA - 256是 `16cbfbd12287508212f22f42dff6ff51cf9b528b906f57f615b080da16dea1ea`。

要在 Intel macOS 开发主机上复制它，下载小官方 Linux 轮，而不安装它，然后使用存储器的 ELF 主机装载器呼叫 NVIDIA 库

```sh
WORK_DIR=$(mktemp -d)
python3 -m pip download --dest "$WORK_DIR" --no-deps --only-binary=:all: \
  --platform manylinux2014_x86_64 --implementation cp --python-version 312 --abi cp312 \
  nvidia-nvfatbin-cu12==12.9.82
WHEEL=$(find "$WORK_DIR" -maxdepth 1 -name 'nvidia_nvfatbin_cu12-12.9.82-*.whl' -print -quit)
echo '16cbfbd12287508212f22f42dff6ff51cf9b528b906f57f615b080da16dea1ea  '"$WHEEL" | shasum -a 256 -c -
python3 -m zipfile -e "$WHEEL" "$WORK_DIR"
clang -std=gnu11 -Wall -Wextra -Werror \
  -Idlss \
  cuda/tests/make_nvfatbin.c dlss/elfhost.c dlss/lnxlibc.c \
  -liconv -pthread -o "$WORK_DIR/make_nvfatbin"
"$WORK_DIR/make_nvfatbin" \
  "$WORK_DIR/nvidia/nvfatbin/lib/libnvfatbin.so.12" \
  cuda/kernels/vector_add.sm_86.cubin "$WORK_DIR/vector_add.sm_86.nvfatbin"
```

帮助器只包含它所要求的不透明的小 ABI 声明，所以它使用 Xcode 命令行工具和 `dlss/elfhost` 建立；不需要正式 nvFatbin 头文件。 其可选的第五个参数是 cubin 元数据名称。 Omitting 它保留了历史的 `vector_add` 标识符并复制了检查固定值。

所产生的容器可以嵌入一个带有 `-Xclang -fcuda-include-gpubinary -Xclang "$WORK_DIR/vector_add.sm_86.nvfatbin"` 的 Clang CUDA 主机物体中。 这将校验编译器生成的登记和主机启动根，而不安装 CUDA 工具包或在编译过程中使用 GPU。 NVIDIA [nvFatbin API 指南](https://docs.nvidia.com/cuda/nvfatbin/) 描述在这里使用的 `nvFatbinAddCubin` 和模擬fatbinbin 创建 APIs。

<a id="clang-generated-host-launch-check"></a>
## Clang 生成的主机启动检查

构建本地 Runtime 和 compile/link 实际数 `<<< >>>` 主机根对登入， NVIDIA - 生成的容器

```sh
make -C cuda build/libcudart_nvk.dylib
(cd cuda && clang++ -x cuda --cuda-host-only --cuda-gpu-arch=sm_86 \
  -nocudainc -nocudalib -Iinclude -I. -include tests/clang_host_compat.h \
  -Xclang -fcuda-include-gpubinary -Xclang kernels/vector_add.sm_86.nvfatbin \
  -c tests/clang_host_stub.cu -o build/clang_host_stub.o)
(cd cuda && clang++ build/clang_host_stub.o -Lbuild -lcudart_nvk \
  -Wl,-rpath,@loader_path -o build/clang_host_vector_add)
```

在一个 RTX 3080 系统 NVK CUDA 原型已安装，运行 `cuda/build/clang_host_vector_add` 。它分配设备缓冲，用 65 元素，并在打印校验和前检查每个结果。主机编译本身是 CPU - 只在一个提取的 SDK ,运行 `./bin/clang_host_vector_add` 从它的根；与库的包装可执行链接 `./bin` 并使用相同的嵌入官方fatbin桶。

<a id="build-a-cuda-c-host-application"></a>
## 构建 CUDA C 主机应用程序

`build-cu-app.sh`在两个阶段都使用相同的 `.cu` 文件：Clang 和 `llc` 编译设备代码为 sm_86 PTX, `ptxjit` 帮助器使用 NVIDIA nvJitLink 来生产一个 Cubin, NVIDIA nvFatbin 来包绕这个 Cubin, 然后主机 Clang 将生成的 `<<< >>>` 根根根根和应用程序链接到 NVK Runtime。 脚本在退出时删除其临时文件，并只写入请求的可执行文件。它不运行可执行文件。

在源检出中构建 Runtime 和编译助手

```sh
make -C cuda
```

设置 NVIDIA0 s Linux x86_64 nvJitLink 和 nvFatbin 库的路径，然后引用脚本。 `CLANG` 和 `LLC` 选择 LLVM 工具，并使用 NVPTX 支持；`HOST_CLANG` 选择 macOS 主机 Clang++。 `NVK_CUDA_SDK` 是可选的，可以指向源树、 `cuda/` 目录或已提取的 SDK 目录。脚本检测源版式( `build/`, `include/`, `tests/`) 或 SDK 版式( `bin/`, `include/`, `tests/`) , 并使用该目录用于 ptxjit、 Fatbin 辅助器、 头文件和 Runtime 库。 默认的 Fatbin 元数据名称是源文件的底号，不包括 `.cu` ; 传递明确的第三个参数来覆盖它。 默认的主机结构为 `x86_64`。

```sh
NVK_CUDA_SDK="$PWD/cuda" \
NVK_CUDA_NVJITLINK=/path/to/libnvJitLink.so.12 \
NVK_CUDA_NVFATBIN=/path/to/libnvfatbin.so.12 \
CLANG=/path/to/llvm/bin/clang \
LLC=/path/to/llvm/bin/llc \
HOST_CLANG=/usr/bin/clang++ \
./cuda/kernels/build-cu-app.sh \
  cuda/tests/clang_host_stub.cu cuda/build/clang_host_custom
```

链接命令将选中的库目录嵌入为 `@rpath` 搜索路径，并添加 `@loader_path` , 因此在 SDK 的 `bin/` 中放置的可执行文件可以在 SDK 移动后找到相邻的库。 对于源树构建，将选中的 `cuda/build/` 目录保留在最后位置，或者在移动校验后重建可执行文件。

<a id="optional-exact-fixture-reproducer"></a>
## 可选的精密复制器

在使用 Xcode 命令行工具和网络访问的 Intel macOS 检出时，可选脚本使用仓库现有的 `dlss/elfhost.c` 和 `dlss/lnxlibc.c` 来运行 Linux nvJitLink 库而不安装它。此路线从 PTX 中重新生成定型，并校验输出为 ELF64 微小的 NVIDIA CUDA `e_machine` 190。 与本地工具组分开，重建上面的命令，且当明确运行时只下载散装nvJitLink轮

```sh
OUTPUT_DIR=$(mktemp -d)
  NVK_REPO_ROOT="$PWD" ./cuda/kernels/rebuild-fixture-nvjitlink.sh "$OUTPUT_DIR"
```

脚本使用的 pins( 匹配 `package/dlss_fetch.sh`) :

- nvJitLink轮 12.9.86:`e3f1171dbdc83c5932a45f0f4c99180a70de9bd2718c1ab77d14104f6d7147f9`
- 已提取 `libnvJitLink.so.12` : `02d3acb5fe598dd20f0fca3cc03734ad164037a22747a01900561a42d0b8448f`
