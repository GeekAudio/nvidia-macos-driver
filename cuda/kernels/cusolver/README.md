# cuSOLVER Cholesky device kernels

This directory contains native GPU kernels for FP32/FP64 column-major
Cholesky factorization (`potrf`) and solve (`potrs`). They are compiled for
sm_86 and submitted through the CUDA-on-NVK shared queue by the host library.
They contain no CPU solver path.

## Device launch ABI

`cholesky_abi.h` defines the by-value argument structures. `potrf` takes exactly
one 128-thread CTA. `potrs` takes 128 threads per block and a grid of
`ceil(nrhs / 128)` blocks, with one independent thread per right-hand-side
column. `upper == 0` uses the lower triangle; nonzero uses the upper triangle.
All matrix addresses and leading dimensions use column-major element indexing.

The `info` address points to a device `int32_t`. `potrf` writes zero on
success, or the first nonpositive/NaN pivot using the standard 1-based index.
For an info-only `n == 0` launch, lane 0 copies `reserved` to `info`; ordinary
nonempty factorization ignores `reserved`. `potrs` writes zero for nonempty
solves, and follows the same info-only convention for `n == 0`.

`potrf` reads and writes only the selected triangle and leaves the opposite
triangle and `lda` padding untouched. `potrs` modifies only the first `n`
elements of each `B` column, preserving its `ldb` padding. `potrs` assumes
that `A` contains a valid factor produced by `potrf` and does not independently
check its diagonal.

## Rebuild

With the repository LLVM/PTXJIT toolchain and NVIDIA `libnvJitLink.so.12`
available at their default paths, run:

```sh
./cuda/kernels/cusolver/rebuild-cholesky.sh
```

Override `CLANG`, `LLC`, `PTXJIT`, `NVJITLINK`, `PTX_OUTPUT`, or
`CUBIN_OUTPUT` to use another compatible build environment. The script emits
`cholesky.ptx` and `cholesky.sm_86.cubin` and verifies each PTX entry and
cubin parameter ABI. This host-side artifact check does not execute the
kernels or establish numerical behavior on a GPU.
