# cuSPARSE CSR and CSC SpMV

The native compatibility library accepts CSR and CSC descriptors with separate
32- or 64-bit offset and index types. It supports zero- and one-based indices,
real FP32 and FP64 data and computation, and host or device alpha/beta scalars.
It implements non-transpose and transpose, with conjugate-transpose equivalent
to transpose for real data.

The kernel reads one compressed segment per thread. Dot-product mode uses a
compensated sum. The other orientation scales the output then uses GPU atomic
adds. Both launches use the selected CUDA stream. Atomic addition order can
vary between runs. The kernels require zero workspace. Preprocessing validates
the descriptor combination and has no cached state.

The sm_86 image has one 120-byte argument block and does not require
thread-local storage. Rebuild it with a Clang/LLVM 21 NVPTX toolchain and the
pinned nvJitLink version used by the SDK:

```sh
CLANG=clang LLC=llc PTXJIT=./cuda/build/ptxjit NVJITLINK=/path/to/libnvJitLink.so.12 \
    ./cuda/kernels/cusparse/rebuild-spmv.sh
```

`NVK_CUSPARSE_SPMV_CUBIN` overrides the image bundled in the SDK. The
compatibility library uses the cuSPARSE 12.5.10 reference ABI from CUDA 12.9.1.
The [official SpMV API](https://docs.nvidia.com/cuda/archive/12.9.1/cusparse/index.html#cusparsespmv)
describes the descriptor contract. See the SDK compatibility matrix for the
tested subset.
