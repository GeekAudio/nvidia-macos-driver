# cuBLAS single precision batched STRSM

[简体中文](CUBLAS-SOLVES.zh-CN.md)

Archived development reference. See the [experiment index](README.md) for scope.

`cublasStrsmBatched` is implemented by one GPU thread per independent right
hand side. The thread performs forward or backward substitution using the
device-resident A and B pointer arrays, which are read in the handle's selected
stream. FP32 supports left and right solves, upper and lower matrices, N/T/C
operations, and unit or non-unit diagonals. The inverse operation is not
scaled; STRSM applies the supplied `alpha` to B before solving, as specified
by cuBLAS.

The current kernel targets sm_86. It does not copy pointer-array entries to
the host or use a CPU fallback. Callers must supply valid device matrices in
those arrays. The implementation validates the pointer-array allocation ranges
but does not dereference their members on the host.

Rebuild the verified fixture with:

```sh
cuda/kernels/cublas/rebuild_strsm.sh
```

The script accepts `CLANG`, `LLC`, `BUILD_DIR`, `NVJITLINK`, `PTX_OUTPUT`, and
`CUBIN_OUTPUT` overrides. `build_strsm_ptx.sh` verifies the entry parameter
size; `build_strsm_cubin.sh` verifies the linked ELF entry and `KPARAM_INFO`.

## Typed TRSM entry points

The typed TRSM kernel family adds `cublasStrsm_v2`, `cublasDtrsm_v2`,
`cublasCtrsm_v2`, and `cublasZtrsm_v2`, plus D/C/Z batched entry points. It
reuses the single-thread-per-right-hand-side substitution model. The kernels
support left and right solves, upper and lower triangles, N/T/C operations,
unit and non-unit diagonals, and host or device alpha scalars. Complex C
operations conjugate the matrix; real C operations follow T semantics.

Batched A and B pointer arrays stay on the device and are read in the selected
handle stream. The host validates the pointer-array allocations but cannot
validate each device pointer stored in those arrays. The implementation targets
sm_86; its kernel build script checks PTX/cubin entry layouts and rejects
thread-local storage.

Rebuild the typed kernel artifacts with:

```sh
cuda/kernels/cublas/build_trsm_typed.sh
```

## Batched LU factorization and solve

The batched LU kernel family implements `cublasS/D/C/ZgetrfBatched` and
`cublasS/D/C/ZgetrsBatched` for sm_86. It keeps `Aarray` and `Barray` as
GPU-resident arrays of device pointers. The contiguous `PivotArray` and
`devIpiv` buffers contain `n * batchSize` one-based pivots; a null pivot
pointer requests a no-pivot factorization or solve. `getrfBatched` writes a
device `infoArray[batch]`; `getrsBatched` reports argument status through the
single host `info` output. Complex solves support N/T/C, including conjugate
transpose.

Rebuild and verify the S/D/C/Z kernel entries with:

```sh
cuda/kernels/cublas/rebuild_lu_batched.sh
```

The script verifies all eight PTX/cubin entries and their 56-byte parameter
blocks. The GPU comparison fixture is `cuda/tests/cublas_lu_batched_gpu.c`; it
covers pivoted factorization, per-batch singular info, solves, complex
conjugate-transpose and null pivots. Build its host objects and the official
cuBLAS ABI assertions with
`cuda/tests/build_cublas_lu_batched_host_fixtures.sh` after setting the
official CUDA 12.9 include-directory overrides described by that script.

## Batched QR factorization

`cublasSgeqrfBatched`, `cublasDgeqrfBatched`, `cublasCgeqrfBatched` and
`cublasZgeqrfBatched` apply Householder QR to each column-major matrix in a
device-resident `Aarray`. The device-resident `TauArray` contains one pointer
per matrix, and each vector stores `min(m, n)` reflector coefficients. The
host `info` scalar reports argument validation (`0` for valid parameters and
the negative argument position for an invalid one); numerical rank is not
reported by this API. Rank-deficient and all-zero matrices still receive a QR
factorization with zero reflectors where appropriate.

The sm_86 kernel launches one block per matrix, reads both pointer tables on
the handle stream, and preserves column padding. Rebuild the four-entry fixture
with:

```sh
cuda/kernels/cublas/rebuild_geqrf_batched.sh
```

The host fixture compiles against NVIDIA's official cuBLAS/CUDA headers and
checks the exported ABI. The numerical client reconstructs Q and R for S/D/C/Z
inputs, including rank-deficient and zero matrices, then verifies padding,
zero-batch handling and invalid-argument positions.

## Batched least-squares solve

`cublasS/D/C/ZgelsBatched` support non-transposed overdetermined systems
(`m >= n`). The device pointer tables contain column-major `Aarray` and
`Carray` matrices. Each `Carray` matrix is input/output: its leading `n` rows
receive the solution and its remaining `m-n` rows contain the transformed
residual. `Aarray` is overwritten with the Householder QR factors. The host
`info` output reports argument validation; optional device `devInfoArray`
reports the one-based first zero diagonal in each `R` factor. A deficient
system skips triangular division and leaves the transformed right-hand side
available for diagnosis.

The sm_86 implementation fuses QR, application of `Q^H` to every right-hand
side, rank detection and triangular back substitution in one block per batch
matrix. It accepts a null `devInfoArray`, handles `nrhs == 0`, and clears
`devInfoArray` for zero-column systems. Rebuild and ABI-check all four entries
with:

```sh
cuda/kernels/cublas/rebuild_gels_batched.sh
```

The GPU fixture compares real and complex least-squares solutions and residual
norms for S/D/C/Z, checks rank-deficiency reporting and padding, and validates
the host ABI against NVIDIA's official headers.
