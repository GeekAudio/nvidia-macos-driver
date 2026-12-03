# cuSPARSE CSR and CSC SpMV and SpMM

The native compatibility library accepts CSR and CSC descriptors with separate
32- or 64-bit offset and index types. It supports zero- and one-based indices,
real FP32 and FP64 data and computation, and host or device alpha/beta scalars.
It implements non-transpose and transpose, with conjugate-transpose equivalent
to transpose for real data.

SpMM accepts independently row- or column-major dense B and C, including
padded leading dimensions. Strided batches accept CSR A and dense B and C.
A singleton sparse or dense input can broadcast across C batches. C batch
spans must be disjoint. The default, CSR ALG1, and CSR ALG2 selectors use the
same kernels. The deterministic CSR ALG3 selector is available for unbatched
CSR with non-transposed A and non-conjugate B.

Each thread reads a compressed segment for one output in SpMV or one dense
column in SpMM. Dot products use compensated accumulation. The scatter path
scales the output, then adds each contribution with GPU atomics. Both launches
use the selected CUDA stream. Atomic addition order can vary between runs.
The kernels require zero workspace. Preprocessing validates descriptor metadata.

The sm_86 SpMV and SpMM images each use one argument block, with 120 and 200
bytes respectively. They use registers and global memory for computation.
Rebuild each using Clang/LLVM 21 NVPTX and the SDK's pinned nvJitLink version.

```sh
CLANG=clang LLC=llc PTXJIT=./cuda/build/ptxjit NVJITLINK=/path/to/libnvJitLink.so.12 \
    ./cuda/kernels/cusparse/rebuild-spmv.sh ./cuda/kernels/cusparse spmv
CLANG=clang LLC=llc PTXJIT=./cuda/build/ptxjit NVJITLINK=/path/to/libnvJitLink.so.12 \
    ./cuda/kernels/cusparse/rebuild-spmv.sh ./cuda/kernels/cusparse spmm
```

`NVK_CUSPARSE_SPMV_CUBIN` and `NVK_CUSPARSE_SPMM_CUBIN` override the bundled
images. The compatibility library uses the cuSPARSE 12.5.10 reference ABI from
CUDA 12.9.1. See the SDK [compatibility matrix](../../COMPATIBILITY.md) for
verified coverage. [NVIDIA SpMV API](https://docs.nvidia.com/cuda/archive/12.9.1/cusparse/index.html#cusparsespmv) · [NVIDIA SpMM API](https://docs.nvidia.com/cuda/archive/12.9.1/cusparse/index.html#cusparsespmm)
