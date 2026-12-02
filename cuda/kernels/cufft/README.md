# Single-precision FFT kernels

These NVIDIA CUDA ELF kernels provide the device portion of the experimental
NVK-backed single-precision cuFFT subset. The sm_86 cubin exposes seven
out-of-place kernels.

| Entry point | Purpose |
| --- | --- |
| `nvk_cufft_bit_reverse` | Reorder batched complex input before a radix-2 FFT. |
| `nvk_cufft_radix2_stage` | Run one batched radix-2 butterfly stage. Launch the stages in increasing order. |
| `nvk_cufft_dft_fallback` | Compute a batched direct DFT for supported small lengths that are not powers of two. |
| `nvk_cufft_expand_real` | Expand real input to complex values with a zero imaginary part. |
| `nvk_cufft_pack_hermitian` | Store the first `N/2 + 1` complex bins of a real-input transform. |
| `nvk_cufft_expand_hermitian` | Reconstruct the full complex spectrum from `N/2 + 1` bins, including odd lengths. |
| `nvk_cufft_extract_real` | Write the real component after an inverse real transform. |

Each call uses ordinary scalar CUDA kernel parameters. The complex value ABI is
two adjacent FP32 values in `fft32_abi.h`. All kernels use contiguous batches.
The host generates the forward complex roots once per plan in an `N`-element
table. The radix-2 path uses the first half. The direct fallback uses the full
table and performs O(N²) arithmetic per batch. Each output advances through the
root table with a modulo-`N` index instead of recursively multiplying roots;
the fallback accumulates in FP64 before storing FP32 results. The public integer length can express powers
of two up to `2^30`. Each plan must also fit the available memory, the device
grid limit and 32-bit kernel indexing. Other lengths are limited to 512.

Forward and inverse transforms are unnormalized, matching cuFFT. `cufftSetStream`
selects the stream used to enqueue work. The kernels operate on distinct input
and output buffers; the host API stages in-place requests through plan-owned
workspace. Real output uses `N/2 + 1` complex values for both odd and even `N`.

The RTX 3080 `sm_86` tests passed C2C lengths 1, 7, 16 and 511, batches, in-place C2C,
odd and even R2C/C2R, in-place padded real layouts, and a 65,536-point shifted
impulse against CPU and analytic references. These checks also verify stream
selection and buffer guards. This is a single-precision API; multidimensional
cuFFT is not supported.

## Rebuild

The CUDA C source is compiled to PTX with the repository's Clang/LLVM NVPTX
compiler script. NVIDIA nvJitLink 12.9.86 creates the little-endian ELF64 sm_86
cubin used by the NVK binary-import path.

```sh
CLANG=/path/to/llvm/bin/clang LLC=/path/to/llvm/bin/llc \
  ./cuda/kernels/cufft/build_ptx.sh
./cuda/kernels/cufft/build_cubin.sh \
  ./cuda/build/ptxjit /path/to/libnvJitLink.so.12
```

No GPU was used to generate the fixture. The cubin has the seven global kernel
entries above and no text relocation or external device-math helper.

SHA-256:

- CUDA C source: `63012057a4291000ec1bfcd48d9bf1fe2f3e179e3f86e413aa655a7c4f3ce3ef`
- PTX: `4a8f7d3a1aca6aea34313a9971f9d83e68e625d243a60095e96dfc6a27826e2d`
- sm_86 cubin: `35542b0494b8a64eb71912d033ddd3ea67e3b04ef95d179b7a744246d6b6bc4b`
