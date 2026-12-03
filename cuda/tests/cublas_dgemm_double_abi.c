#include <cublas_v2.h>

/* CUDA Toolkit 12.9 cublas_v2.h public entrypoint function types. */
typedef cublasStatus_t(CUBLASWINAPI *cuda129_cublas_dgemm_v2_t)(
    cublasHandle_t,
    cublasOperation_t,
    cublasOperation_t,
    int,
    int,
    int,
    const double *,
    const double *,
    int,
    const double *,
    int,
    const double *,
    double *,
    int);

typedef cublasStatus_t(CUBLASWINAPI *cuda129_cublas_dgemm_strided_batched_t)(
    cublasHandle_t,
    cublasOperation_t,
    cublasOperation_t,
    int,
    int,
    int,
    const double *,
    const double *,
    int,
    long long int,
    const double *,
    int,
    long long int,
    const double *,
    double *,
    int,
    long long int,
    int);

_Static_assert(__builtin_types_compatible_p(__typeof__(&cublasDgemm_v2),
                                            cuda129_cublas_dgemm_v2_t),
               "cublasDgemm_v2 must retain the CUDA 12.9 ABI");
_Static_assert(__builtin_types_compatible_p(__typeof__(&cublasDgemmStridedBatched),
                                            cuda129_cublas_dgemm_strided_batched_t),
               "cublasDgemmStridedBatched must retain the CUDA 12.9 ABI");
