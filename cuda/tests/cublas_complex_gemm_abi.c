#include <cublas_v2.h>

/* CUDA Toolkit 12.9 public cuBLAS complex GEMM entrypoint signatures. */
typedef cublasStatus_t(CUBLASWINAPI *cuda129_cublas_cgemm_v2_t)(
    cublasHandle_t,
    cublasOperation_t,
    cublasOperation_t,
    int,
    int,
    int,
    const cuComplex *,
    const cuComplex *,
    int,
    const cuComplex *,
    int,
    const cuComplex *,
    cuComplex *,
    int);

typedef cublasStatus_t(CUBLASWINAPI *cuda129_cublas_zgemm_v2_t)(
    cublasHandle_t,
    cublasOperation_t,
    cublasOperation_t,
    int,
    int,
    int,
    const cuDoubleComplex *,
    const cuDoubleComplex *,
    int,
    const cuDoubleComplex *,
    int,
    const cuDoubleComplex *,
    cuDoubleComplex *,
    int);

typedef cublasStatus_t(CUBLASWINAPI *cuda129_cublas_cgemm_strided_batched_t)(
    cublasHandle_t,
    cublasOperation_t,
    cublasOperation_t,
    int,
    int,
    int,
    const cuComplex *,
    const cuComplex *,
    int,
    long long int,
    const cuComplex *,
    int,
    long long int,
    const cuComplex *,
    cuComplex *,
    int,
    long long int,
    int);

typedef cublasStatus_t(CUBLASWINAPI *cuda129_cublas_zgemm_strided_batched_t)(
    cublasHandle_t,
    cublasOperation_t,
    cublasOperation_t,
    int,
    int,
    int,
    const cuDoubleComplex *,
    const cuDoubleComplex *,
    int,
    long long int,
    const cuDoubleComplex *,
    int,
    long long int,
    const cuDoubleComplex *,
    cuDoubleComplex *,
    int,
    long long int,
    int);

_Static_assert(__builtin_types_compatible_p(__typeof__(&cublasCgemm_v2),
                                            cuda129_cublas_cgemm_v2_t),
               "cublasCgemm_v2 must retain the CUDA 12.9 ABI");
_Static_assert(__builtin_types_compatible_p(__typeof__(&cublasZgemm_v2),
                                            cuda129_cublas_zgemm_v2_t),
               "cublasZgemm_v2 must retain the CUDA 12.9 ABI");
_Static_assert(__builtin_types_compatible_p(
                   __typeof__(&cublasCgemmStridedBatched),
                   cuda129_cublas_cgemm_strided_batched_t),
               "cublasCgemmStridedBatched must retain the CUDA 12.9 ABI");
_Static_assert(__builtin_types_compatible_p(
                   __typeof__(&cublasZgemmStridedBatched),
                   cuda129_cublas_zgemm_strided_batched_t),
               "cublasZgemmStridedBatched must retain the CUDA 12.9 ABI");

_Static_assert(sizeof(cuComplex) == 8 && _Alignof(cuComplex) == 8,
               "CUDA cuComplex storage ABI");
_Static_assert(sizeof(cuDoubleComplex) == 16 && _Alignof(cuDoubleComplex) == 16,
               "CUDA cuDoubleComplex storage ABI");
