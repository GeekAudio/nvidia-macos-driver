# `vector_add` sm_86 kernel fixture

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

On a GeForce RTX 3080, the Driver API prototype passed launches with `n = 1, 64, 65, 4099` and
64 threads per block; output values and guard words passed for all four sizes.

## Optional exact-fixture reproducer

On an Intel macOS checkout with Xcode Command Line Tools and network access, the optional script
uses the repository's existing `dlss/elfhost.c` and `dlss/lnxlibc.c` to run the Linux nvJitLink
library without installing it. This route regenerates the fixture from PTX and verifies the output
is little-endian ELF64 with NVIDIA CUDA `e_machine` 190. It is separate from the local Toolkit
rebuild commands above and downloads only the hash-pinned nvJitLink wheel when explicitly run:

```sh
OUTPUT_DIR=$(mktemp -d)
./cuda/kernels/rebuild-fixture-nvjitlink.sh "$OUTPUT_DIR"
```

Pins used by the script (matching `package/dlss_fetch.sh`):

- nvJitLink wheel 12.9.86: `e3f1171dbdc83c5932a45f0f4c99180a70de9bd2718c1ab77d14104f6d7147f9`
- Extracted `libnvJitLink.so.12`: `02d3acb5fe598dd20f0fca3cc03734ad164037a22747a01900561a42d0b8448f`
