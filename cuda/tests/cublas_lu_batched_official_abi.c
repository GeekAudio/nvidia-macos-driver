#define CUBLASAPI
#include <cublas_v2.h>

typedef cublasStatus_t (*cublas_sgetrf_batched_signature)(
    cublasHandle_t, int, float *const [], int, int *, int *, int);
typedef cublasStatus_t (*cublas_dgetrf_batched_signature)(
    cublasHandle_t, int, double *const [], int, int *, int *, int);
typedef cublasStatus_t (*cublas_sgetrs_batched_signature)(
    cublasHandle_t, cublasOperation_t, int, int, const float *const [], int,
    const int *, float *const [], int, int *, int);
typedef cublasStatus_t (*cublas_dgetrs_batched_signature)(
    cublasHandle_t, cublasOperation_t, int, int, const double *const [], int,
    const int *, double *const [], int, int *, int);
typedef cublasStatus_t (*cublas_cgetrf_batched_signature)(
    cublasHandle_t, int, cuComplex *const [], int, int *, int *, int);
typedef cublasStatus_t (*cublas_zgetrf_batched_signature)(
    cublasHandle_t, int, cuDoubleComplex *const [], int, int *, int *, int);
typedef cublasStatus_t (*cublas_cgetrs_batched_signature)(
    cublasHandle_t, cublasOperation_t, int, int, const cuComplex *const [], int,
    const int *, cuComplex *const [], int, int *, int);
typedef cublasStatus_t (*cublas_zgetrs_batched_signature)(
    cublasHandle_t, cublasOperation_t, int, int, const cuDoubleComplex *const [], int,
    const int *, cuDoubleComplex *const [], int, int *, int);

_Static_assert(__builtin_types_compatible_p(__typeof__(&cublasSgetrfBatched),
                                             cublas_sgetrf_batched_signature),
               "official SgetrfBatched ABI");
_Static_assert(__builtin_types_compatible_p(__typeof__(&cublasDgetrfBatched),
                                             cublas_dgetrf_batched_signature),
               "official DgetrfBatched ABI");
_Static_assert(__builtin_types_compatible_p(__typeof__(&cublasSgetrsBatched),
                                             cublas_sgetrs_batched_signature),
               "official SgetrsBatched ABI");
_Static_assert(__builtin_types_compatible_p(__typeof__(&cublasDgetrsBatched),
                                             cublas_dgetrs_batched_signature),
               "official DgetrsBatched ABI");
_Static_assert(__builtin_types_compatible_p(__typeof__(&cublasCgetrfBatched),
                                             cublas_cgetrf_batched_signature),
               "official CgetrfBatched ABI");
_Static_assert(__builtin_types_compatible_p(__typeof__(&cublasZgetrfBatched),
                                             cublas_zgetrf_batched_signature),
               "official ZgetrfBatched ABI");
_Static_assert(__builtin_types_compatible_p(__typeof__(&cublasCgetrsBatched),
                                             cublas_cgetrs_batched_signature),
               "official CgetrsBatched ABI");
_Static_assert(__builtin_types_compatible_p(__typeof__(&cublasZgetrsBatched),
                                             cublas_zgetrs_batched_signature),
               "official ZgetrsBatched ABI");
