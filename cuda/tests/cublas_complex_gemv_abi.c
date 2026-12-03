#include <cublas_v2.h>

/* CUDA Toolkit 12.9 public cuBLAS complex GEMV signatures. */
typedef cublasStatus_t(CUBLASWINAPI *cuda129_cublas_cgemv_v2_t)(
    cublasHandle_t, cublasOperation_t, int, int,
    const cuComplex *, const cuComplex *, int, const cuComplex *, int,
    const cuComplex *, cuComplex *, int);
typedef cublasStatus_t(CUBLASWINAPI *cuda129_cublas_zgemv_v2_t)(
    cublasHandle_t, cublasOperation_t, int, int,
    const cuDoubleComplex *, const cuDoubleComplex *, int,
    const cuDoubleComplex *, int, const cuDoubleComplex *,
    cuDoubleComplex *, int);

_Static_assert(__builtin_types_compatible_p(__typeof__(&cublasCgemv_v2),
                                            cuda129_cublas_cgemv_v2_t),
               "cublasCgemv_v2 must retain the CUDA 12.9 ABI");
_Static_assert(__builtin_types_compatible_p(__typeof__(&cublasZgemv_v2),
                                            cuda129_cublas_zgemv_v2_t),
               "cublasZgemv_v2 must retain the CUDA 12.9 ABI");
_Static_assert(sizeof(cuComplex) == 8 && _Alignof(cuComplex) == 8,
               "CUDA cuComplex storage ABI");
_Static_assert(sizeof(cuDoubleComplex) == 16 && _Alignof(cuDoubleComplex) == 16,
               "CUDA cuDoubleComplex storage ABI");
