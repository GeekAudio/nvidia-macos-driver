# cuBLASLt single-kernel GEMM fixture

`gemm.cu` implements one output element per thread for batched GEMM. It uses
FP32 accumulation and native PTX conversions/FMA for FP32, FP16, and BF16
storage. Matrix strides are in elements and are independent for A, B, C, and D.
The host resolves transpose and row/column order into logical A[M,K], B[K,N],
and C/D[M,N] row/column strides. A zero input stride broadcasts that axis,
including `C` row/column or batch stride zero. The host must reject output
overlap and validate address/grid bounds.

The launch is one by-value `nvk_cublaslt_gemm_params` argument (168 bytes,
8-byte aligned), 128 threads per block, and
`ceil(batch_count * m * n / 128)` blocks. `beta == 0` skips reading C;
`alpha == 0` or `k == 0` skips reading A and B. `d_type` determines the
rounded output storage type independently of input and C types.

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
