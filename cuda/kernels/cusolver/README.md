# cuSOLVER device kernels

## Cholesky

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

## LU factorization and solve

`lu_abi.h` defines the by-value arguments for `getrf` and `getrs`.
GETRF uses one 128-thread block to select pivots, swap rows and update the
trailing matrix. One thread per right-hand side performs the triangular
solves and applies the pivots. Each solve block checks the factor diagonal
and pivot indices before updating any right-hand side. Block zero writes
the device info value.

The factorization supports FP32 and FP64 matrices, rectangular extents,
and both pivot index widths. Set the pivot address to zero to omit row
swaps. The solve sets its transpose flag for both transposed and conjugate
transposed real data. Logical matrix elements use column-major indexing;
the GPU kernels preserve leading-dimension padding.

Run `./cuda/kernels/cusolver/rebuild-lu.sh` with the toolchain above to
rebuild and verify the LU fixture. As with Cholesky, this checks the
generated images and parameter ABI. Run `make -C cuda test-cusolver-lu`
with the NVK driver and RTX 3080 to validate the device results.

## Real QR factorization

`geqrf_abi.h` defines the by-value arguments for real `Sgeqrf` and `Dgeqrf`.
The sm_86 kernels perform column-major Householder QR in one 128-thread CTA.
They overwrite `A` with the upper trapezoidal `R` and the Householder vectors
below its diagonal, write one `tau` value per `min(m,n)` reflector, and write
zero to device `info`. The kernels preserve leading-dimension padding and do
not use device workspace; typed `geqrf_bufferSize` queries therefore return
`lwork == 0`. They support FP32 and FP64 real inputs. Complex QR and the newer
generic X APIs are not implemented here.

This first implementation favors a small, allocation-free kernel over large
matrix throughput: it serializes the reflector steps and uses one CTA. Rebuild
and statically verify the sm_86 image with
`./cuda/kernels/cusolver/rebuild-geqrf.sh`. The host-side cubin/ABI check does
not run the kernel; the numerical GPU test is `make -C cuda test-cusolver-qr`
once its build target is integrated.

## Apply real Householder reflectors

The `Sormqr` and `Dormqr` kernels apply the `geqrf` reflectors to an existing
matrix from either side, with optional transpose. The kernels preserve the
destination's column padding. The real conjugate-transpose case uses the
same reflector order as transpose. Both typed workspace queries return
zero. Rebuild and verify the sm_86 fixture with
`./cuda/kernels/cusolver/rebuild-ormqr.sh`. The hardware test compares the
result against an explicitly formed CPU Q.

## Inverse from a Cholesky factor

The real `Spotri` and `Dpotri` kernels use a 128-thread block and an
`n*n` scalar workspace to solve through the stored triangular factor.
They preserve the other triangle and leading-dimension padding, and
write the first zero diagonal to device `info` as a 1-based index.
Rebuild the 40-byte launch ABI fixture with
`./cuda/kernels/cusolver/rebuild-potri.sh`.
