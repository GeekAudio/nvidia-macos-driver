# `vector_add` sm_86 kernel fixture

[简体中文](https://github.com/GeekAudio/Hackintosh-cuda/blob/main/cuda/kernels/README.zh-CN.md)

This directory provides a small kernel for the CUDA Driver API prototype:

```c
extern "C" __global__ void vector_add(
    const unsigned *a, const unsigned *b, unsigned *out, unsigned n);
```

It uses a one-dimensional grid with 64 threads per block. Thread `i` writes
`out[i] = a[i] + b[i]` only when `i < n`. Use `ceil(n / 64)` blocks; skip the launch for
`n == 0`, since CUDA rejects a zero-sized grid.

## Local rebuild with the CUDA Toolkit

From the repository root, with a Linux CUDA Toolkit that supports Ampere, rebuild from the readable CUDA C source:

```sh
OUTPUT_DIR=$(mktemp -d)
nvcc -O2 -arch=sm_86 --cubin cuda/kernels/vector_add.cu -o "$OUTPUT_DIR/vector_add.nvcc.cubin"
```

Or assemble the checked-in PTX directly:

```sh
OUTPUT_DIR=$(mktemp -d)
ptxas -arch=sm_86 -o "$OUTPUT_DIR/vector_add.ptxas.cubin" cuda/kernels/vector_add.ptx
```

These are standard source rebuilds. Compiler versions may produce different cubin bytes, so their
outputs are not expected to match the checked-in fixture digest.

## Checked-in fixture provenance

`vector_add.sm_86.cubin` is a 2,984-byte NVIDIA CUDA ELF cubin generated from the checked-in
`vector_add.ptx` with NVIDIA nvJitLink 12.9.86 and `-arch=sm_86`. The PTX `.target` is also
`sm_86`, which is encoded in the cubin ELF `e_flags` for NVK architecture selection. The `.cu` file
is the readable equivalent; it was not the direct input used to make this fixture. The PTX source
was authored for this kernel and linked by nvJitLink; it was not produced from `.cu` by nvcc or NVRTC.

SHA-256 values:

- Cubin fixture: `a336cfd476527d3cbf2b34941a4528c20f1a5c28257c36062e6f10bb6998256e`
- PTX input: `6592b1025383c3aada3d247c99ba630f5b8fb9bbc2618babf7bf3a88f9e5c667`
- CUDA C reference: `7c519a637dc3b890f7b8a75665e8f655cd7ff5e655efa71032c370b6c97c928b`

`vector_add.clang.ptx` is a separate device image generated from `vector_add.cu` by
Clang/LLVM 21.1.8. It has PTX version 7.1 and `.target sm_86`; it was not used to build the
NVIDIA cubin above. The PTX compile uses Clang's built-in CUDA variable declarations and does
not need the CUDA Toolkit headers or `libdevice` for this kernel.

With a Clang CUDA frontend and `llc` that register the NVPTX backend, regenerate it from the
repository root:

```sh
OUTPUT_DIR=$(mktemp -d)
CLANG=/path/to/llvm/bin/clang LLC=/path/to/llvm/bin/llc \
  ./cuda/kernels/compile-cu-sm86-ptx.sh \
  cuda/kernels/vector_add.cu "$OUTPUT_DIR/vector_add.clang.ptx"
```

This compiles device code only. It does not provide full CUDA header coverage, NVRTC,
`ptxas`, a cubin, or a host executable. The generated PTX fixture SHA-256 is
`4c2b8926166d29acd648e3cc6ea9bff06a26d94edc2c400baec8db0fb80474e6`.

`vector_add.sm_86.nvfatbin` is a separate 3,080-byte container produced by NVIDIA nvFatbin
12.9.82 from that checked-in cubin with `nvFatbinAddCubin("86", "vector_add")` and compression
disabled. It contains one ELF entry: kind 2, sm_86, 80-byte entry header, 2,984-byte payload,
compression sizes zero, and flags `0x15`. The shared fatbin parser extracts a byte-identical cubin.
Its SHA-256 is `343cbe0dbc4ce0e84d7cad4952cc3cf20882d16915feb4410c56a1cd678b096a`.
The official Linux wheel used to generate it is not bundled; its SHA-256 is
`16cbfbd12287508212f22f42dff6ff51cf9b528b906f57f615b080da16dea1ea`.

To reproduce it on an Intel macOS development host, download the small official Linux wheel without
installing it, then use the repository's ELF host loader to call NVIDIA's library:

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

The helper contains only the small opaque-handle ABI declarations it calls, so it builds with
the Xcode Command Line Tools and `dlss/elfhost`; the official nvFatbin header is not needed. Its
optional fifth argument is the cubin metadata name. Omitting it keeps the historical
`vector_add` identifier and reproduces the checked-in fixture.

The resulting container can be embedded in an actual Clang CUDA host object with
`-Xclang -fcuda-include-gpubinary -Xclang "$WORK_DIR/vector_add.sm_86.nvfatbin"`. This verifies
compiler-generated registration and host launch stubs without installing a CUDA Toolkit or using a
GPU during compilation. NVIDIA's [nvFatbin API guide](https://docs.nvidia.com/cuda/nvfatbin/) describes
the `nvFatbinAddCubin` and in-memory fatbin creation APIs used here.

## Clang-generated host launch check

Build the local Runtime and compile/link the actual `<<< >>>` host stub against the checked-in,
NVIDIA-generated container:

```sh
make -C cuda build/libcudart_nvk.dylib
(cd cuda && clang++ -x cuda --cuda-host-only --cuda-gpu-arch=sm_86 \
  -nocudainc -nocudalib -Iinclude -I. -include tests/clang_host_compat.h \
  -Xclang -fcuda-include-gpubinary -Xclang kernels/vector_add.sm_86.nvfatbin \
  -c tests/clang_host_stub.cu -o build/clang_host_stub.o)
(cd cuda && clang++ build/clang_host_stub.o -Lbuild -lcudart_nvk \
  -Wl,-rpath,@loader_path -o build/clang_host_vector_add)
```

On an RTX 3080 system with the NVK CUDA prototype installed, run
`cuda/build/clang_host_vector_add`. It allocates device buffers, launches the Clang-generated stub
with 65 elements, and checks every result before printing its checksum. Host compilation itself is
CPU-only. In an extracted SDK, run `./bin/clang_host_vector_add` from its root; the packaged
executable links to the libraries in `./bin` and uses the same embedded official fatbin.

## Build a CUDA C host application

`build-cu-app.sh` uses the same `.cu` file in both phases: Clang and `llc` compile device code to
sm_86 PTX, the `ptxjit` helper uses NVIDIA nvJitLink to produce a cubin, NVIDIA nvFatbin wraps
that cubin, then host Clang compiles the generated `<<< >>>` stubs and links the application to
the NVK Runtime. The script removes its temporary files on exit and writes only the requested
executable. It does not run the executable.

Build the Runtime and compiler helpers in a source checkout:

```sh
make -C cuda
```

Set the paths to NVIDIA's Linux x86_64 nvJitLink and nvFatbin libraries, then invoke the script.
`CLANG` and `LLC` select LLVM tools with NVPTX support; `HOST_CLANG` selects macOS host Clang++.
`NVK_CUDA_SDK` is optional and can point to the source tree, its `cuda/` directory, or an extracted
SDK directory. The script detects the source layout (`build/`, `include/`, `tests/`) or SDK layout
(`bin/`, `include/`, `tests/`) and uses that directory for ptxjit, the fatbin helper, headers, and
Runtime library. The default fatbin metadata name is the source file's basename without `.cu`;
pass an explicit third argument to override it. The default host architecture is `x86_64`.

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

The link command embeds the selected library directory as an `@rpath` search path and also adds
`@loader_path`, so an executable placed in the SDK's `bin/` can find its adjacent libraries after
the SDK is moved. For a source-tree build, keep the selected `cuda/build/` directory at its final
location or rebuild the executable after moving the checkout.

## Optional exact-fixture reproducer

On an Intel macOS checkout with Xcode Command Line Tools and network access, the optional script
uses the repository's existing `dlss/elfhost.c` and `dlss/lnxlibc.c` to run the Linux nvJitLink
library without installing it. This route regenerates the fixture from PTX and verifies the output
is little-endian ELF64 with NVIDIA CUDA `e_machine` 190. It is separate from the local Toolkit
rebuild commands above and downloads only the hash-pinned nvJitLink wheel when explicitly run:

```sh
OUTPUT_DIR=$(mktemp -d)
  NVK_REPO_ROOT="$PWD" ./cuda/kernels/rebuild-fixture-nvjitlink.sh "$OUTPUT_DIR"
```

Pins used by the script (matching `package/dlss_fetch.sh`):

- nvJitLink wheel 12.9.86: `e3f1171dbdc83c5932a45f0f4c99180a70de9bd2718c1ab77d14104f6d7147f9`
- Extracted `libnvJitLink.so.12`: `02d3acb5fe598dd20f0fca3cc03734ad164037a22747a01900561a42d0b8448f`
