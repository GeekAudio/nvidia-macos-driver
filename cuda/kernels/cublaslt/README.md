# cuBLASLt single-kernel GEMM fixture

[简体中文](https://github.com/GeekAudio/Hackintosh-cuda/blob/main/cuda/kernels/cublaslt/README.zh-CN.md)

`gemm.cu` implements one output element per thread for batched GEMM. It uses
FP32 accumulation and native PTX conversions/FMA for FP32, FP16, and BF16
storage. Matrix strides are in elements and are independent for A, B, C, and D.
The host resolves transpose and row/column order into logical A[M,K], B[K,N],
and C/D[M,N] row/column strides. A zero input stride broadcasts that axis,
including `C` row/column or batch stride zero. The host must reject output
overlap and validate address/grid bounds.

The launch is one by-value `nvk_cublaslt_gemm_params` argument (192 bytes,
8-byte aligned), 128 threads per block, and
`ceil(batch_count * m * n / 128)` blocks. `beta == 0` skips reading C;
`alpha == 0` or `k == 0` skips reading A and B. `d_type` determines the
rounded output storage type independently of input and C types. GELU and
GELU_BIAS apply in FP32 before rounding. The optional bias uses the rows
of D and may have a separate per-batch stride and storage type.

## Rebuild

Use Apple Clang with CUDA device-only mode and an LLVM `llc` with NVPTX support.
PTX ISA 8.0 is requested for the native BF16 conversion instructions. The
checked-in cubin is linked from that PTX with NVIDIA nvJitLink; no GPU is used.

```sh
OUTPUT_DIR=$(mktemp -d)
CLANG=/path/to/apple/clang LLC=/path/to/llvm-22/llc \
  ./cuda/kernels/cublaslt/build_ptx.sh "$OUTPUT_DIR/gemm.ptx"
./cuda/kernels/cublaslt/build_cubin.sh \
  /path/to/ptxjit /path/to/libnvJitLink.so.12 \
  "$OUTPUT_DIR/gemm.sm_86.cubin" "$OUTPUT_DIR/gemm.ptx"
```

`verify_cubin.py` checks the PTX entry/target and the CUDA ELF target and
`EIATTR_KPARAM_INFO` parameter size. For reproducibility, run `rebuild.sh` twice
into separate output directories and compare both PTX and cubin hashes.

The host ABI is in `gemm_abi.h`; the entry name is `nvk_cublaslt_gemm`.
Default library fixture path: `cuda/kernels/cublaslt/gemm.sm_86.cubin`.
Override it with `NVK_CUBLASLT_GEMM_CUBIN`.

## Classic cuBLAS device pointer arrays

`gemm_batched_ptrarray.cu` implements the device-side matrix-pointer lookup
used by `cublasGemmBatchedEx`. The host submits one kernel to the handle's
selected stream. The kernel reads `Aarray[i]`, `Barray[i]`, and `Carray[i]`
from device memory after that stream's dependencies, so callers can produce
the arrays on another stream and connect it with an event. The host checks
that the array containers fit in registered device allocations; member
addresses must be valid, and output matrices must not overlap. CUDA documents
overlapping output matrices as undefined behavior.

This SDK path supports real FP32, FP16, and BF16 inputs with FP32 accumulation,
FP32 or same-type output, host alpha/beta scalars, and the default GEMM
algorithm. The 80-byte device launch ABI is in
`gemm_batched_ptrarray_abi.h`. Both GEMM kernels use the same conversion and
FMA helpers in `gemm_device_helpers.h`.

Rebuild the pointer-array PTX and cubin with the checked-in scripts:

```sh
CLANG=/path/to/clang LLC=/path/to/llc \
  ./cuda/kernels/cublaslt/build_ptrarray_ptx.sh
./cuda/kernels/cublaslt/build_ptrarray_cubin.sh \
  /path/to/ptxjit /path/to/libnvJitLink.so.12
```

The backend loads `gemm_batched_ptrarray.sm_86.cubin` next to the existing
cuBLASLt kernel, or from `NVK_CUBLAS_GEMM_BATCHED_EX_CUBIN` when explicitly
overridden. The build verifier checks the PTX entry and 80-byte ELF parameter
ABI without running a GPU.

The CUDA 12.9 contract is documented in NVIDIA's
[cuBLAS reference](https://docs.nvidia.com/cuda/archive/12.9.0/cublas/index.html#cublasgemmbatchedex).
