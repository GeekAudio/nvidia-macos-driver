# cuSPARSE COO, CSR and CSC SpMV and SpMM

[简体中文](CUSPARSE.zh-CN.md)

Archived development reference. See the [experiment index](README.md) for scope.

The native compatibility library accepts COO, CSR and CSC descriptors. COO
uses one 32- or 64-bit index type for both coordinate arrays; CSR and CSC accept
separate offset and index types. All formats support zero- and one-based indices,
real FP32 and FP64 data and computation, and host or device alpha/beta scalars.
They implement non-transpose and transpose, with conjugate-transpose equivalent
to transpose for real data.

SpMM accepts independently row- or column-major dense B and C, including
padded leading dimensions. Strided batches accept CSR A and dense B and C.
A singleton sparse or dense input can broadcast across C batches. C batch
spans must be disjoint. The default, CSR ALG1, and CSR ALG2 selectors use the
same kernels. The deterministic CSR ALG3 selector is available for unbatched
CSR with non-transposed A and non-conjugate B.

CSR/CSC kernels read a compressed segment for each output in SpMV or dense
column in SpMM. COO kernels scale the output by beta, then scatter each
coordinate contribution with GPU atomics; SpMM schedules one task per
coordinate and dense output column. COO SpMV work scales with `nnz`; COO SpMM
work scales with `nnz * dense_columns`. Atomic addition order can vary between
runs. All launches use the selected CUDA stream and require zero workspace.
Preprocessing validates descriptor metadata.

The sm_86 SpMV and SpMM images each use one argument block, with 120 and 200
bytes respectively. They use registers and global memory for computation.
Rebuild the CSR/CSC images using Clang/LLVM 21 NVPTX and the SDK's pinned
nvJitLink version. Rebuild the COO images with `rebuild-coo.sh` using the same
toolchain; COO SpMV and SpMM are emitted as `spmv_coo.sm_86.cubin` and
`spmm_coo.sm_86.cubin`.

```sh
CLANG=clang LLC=llc PTXJIT=./cuda/build/ptxjit NVJITLINK=/path/to/libnvJitLink.so.12 \
    ./cuda/kernels/cusparse/rebuild-spmv.sh ./cuda/kernels/cusparse spmv
CLANG=clang LLC=llc PTXJIT=./cuda/build/ptxjit NVJITLINK=/path/to/libnvJitLink.so.12 \
    ./cuda/kernels/cusparse/rebuild-spmv.sh ./cuda/kernels/cusparse spmm
```

`NVK_CUSPARSE_SPMV_CUBIN` and `NVK_CUSPARSE_SPMM_CUBIN` override the bundled
CSR/CSC images. `NVK_CUSPARSE_SPMV_COO_CUBIN` and
`NVK_CUSPARSE_SPMM_COO_CUBIN` override the COO images. The compatibility
library uses the cuSPARSE 12.5.10 reference ABI from CUDA 12.9.1. See the SDK
[compatibility matrix](SDK-API-VALIDATION.md) for verified coverage.
[NVIDIA SpMV API](https://docs.nvidia.com/cuda/archive/12.9.1/cusparse/index.html#cusparsespmv) ·
[NVIDIA SpMM API](https://docs.nvidia.com/cuda/archive/12.9.1/cusparse/index.html#cusparsespmm)

## CSR sparse-sparse matrix product

The `nvk_cusparse_spgemm` kernel uses one 248-byte launch packet. The symbolic
pass counts distinct CSR output coordinates and intermediate products. The
numeric pass emits ordered column indices and FP32 or FP64 values into the
caller's second device workspace. The host copy phase submits the final CSR
copies on the handle stream. Set `NVK_CUSPARSE_SPGEMM_CUBIN` to override the
bundled fixture.

```sh
CLANG=clang LLC=llc PTXJIT=./cuda/build/ptxjit NVJITLINK=/path/to/libnvJitLink.so.12 \
    ./cuda/kernels/cusparse/rebuild-spgemm.sh
```
