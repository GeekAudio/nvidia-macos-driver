# cuBLAS single precision batched STRSM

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
