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
