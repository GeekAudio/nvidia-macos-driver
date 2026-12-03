#include <cublas_v2.h>

typedef cublasStatus_t(CUBLASWINAPI *cuda129_strsm_v2_t)(
    cublasHandle_t, cublasSideMode_t, cublasFillMode_t, cublasOperation_t,
    cublasDiagType_t, int, int, const float *, const float *, int, float *, int);
typedef cublasStatus_t(CUBLASWINAPI *cuda129_dtrsm_v2_t)(
    cublasHandle_t, cublasSideMode_t, cublasFillMode_t, cublasOperation_t,
    cublasDiagType_t, int, int, const double *, const double *, int, double *, int);
typedef cublasStatus_t(CUBLASWINAPI *cuda129_ctrsm_v2_t)(
    cublasHandle_t, cublasSideMode_t, cublasFillMode_t, cublasOperation_t,
    cublasDiagType_t, int, int, const cuComplex *, const cuComplex *, int,
    cuComplex *, int);
typedef cublasStatus_t(CUBLASWINAPI *cuda129_ztrsm_v2_t)(
    cublasHandle_t, cublasSideMode_t, cublasFillMode_t, cublasOperation_t,
    cublasDiagType_t, int, int, const cuDoubleComplex *, const cuDoubleComplex *,
    int, cuDoubleComplex *, int);
typedef cublasStatus_t(CUBLASWINAPI *cuda129_dtrsm_batched_t)(
    cublasHandle_t, cublasSideMode_t, cublasFillMode_t, cublasOperation_t,
    cublasDiagType_t, int, int, const double *, const double *const [], int,
    double *const [], int, int);
typedef cublasStatus_t(CUBLASWINAPI *cuda129_ctrsm_batched_t)(
    cublasHandle_t, cublasSideMode_t, cublasFillMode_t, cublasOperation_t,
    cublasDiagType_t, int, int, const cuComplex *, const cuComplex *const [], int,
    cuComplex *const [], int, int);
typedef cublasStatus_t(CUBLASWINAPI *cuda129_ztrsm_batched_t)(
    cublasHandle_t, cublasSideMode_t, cublasFillMode_t, cublasOperation_t,
    cublasDiagType_t, int, int, const cuDoubleComplex *,
    const cuDoubleComplex *const [], int, cuDoubleComplex *const [], int, int);

#define CHECK_ABI(symbol, type) \
    _Static_assert(__builtin_types_compatible_p(__typeof__(&(symbol)), type), \
                   #symbol " must retain the CUDA 12.9 ABI")
CHECK_ABI(cublasStrsm_v2, cuda129_strsm_v2_t);
CHECK_ABI(cublasDtrsm_v2, cuda129_dtrsm_v2_t);
CHECK_ABI(cublasCtrsm_v2, cuda129_ctrsm_v2_t);
CHECK_ABI(cublasZtrsm_v2, cuda129_ztrsm_v2_t);
CHECK_ABI(cublasDtrsmBatched, cuda129_dtrsm_batched_t);
CHECK_ABI(cublasCtrsmBatched, cuda129_ctrsm_batched_t);
CHECK_ABI(cublasZtrsmBatched, cuda129_ztrsm_batched_t);
#undef CHECK_ABI
