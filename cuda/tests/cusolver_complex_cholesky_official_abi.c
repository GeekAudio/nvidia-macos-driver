/* Legacy complex Cholesky declarations and device pointer-array ABI. */
#include <cusolverDn.h>

typedef cusolverStatus_t(CUSOLVERAPI *cpotrf_buffer_signature)(
    cusolverDnHandle_t, cublasFillMode_t, int, cuComplex *, int, int *);
typedef cusolverStatus_t(CUSOLVERAPI *zpotrf_buffer_signature)(
    cusolverDnHandle_t, cublasFillMode_t, int, cuDoubleComplex *, int, int *);
typedef cusolverStatus_t(CUSOLVERAPI *cpotrf_signature)(
    cusolverDnHandle_t, cublasFillMode_t, int, cuComplex *, int, cuComplex *,
    int, int *);
typedef cusolverStatus_t(CUSOLVERAPI *zpotrf_signature)(
    cusolverDnHandle_t, cublasFillMode_t, int, cuDoubleComplex *, int,
    cuDoubleComplex *, int, int *);
typedef cusolverStatus_t(CUSOLVERAPI *cpotrs_signature)(
    cusolverDnHandle_t, cublasFillMode_t, int, int, const cuComplex *, int,
    cuComplex *, int, int *);
typedef cusolverStatus_t(CUSOLVERAPI *zpotrs_signature)(
    cusolverDnHandle_t, cublasFillMode_t, int, int, const cuDoubleComplex *,
    int, cuDoubleComplex *, int, int *);
typedef cusolverStatus_t(CUSOLVERAPI *cpotrf_batched_signature)(
    cusolverDnHandle_t, cublasFillMode_t, int, cuComplex **, int, int *, int);
typedef cusolverStatus_t(CUSOLVERAPI *zpotrf_batched_signature)(
    cusolverDnHandle_t, cublasFillMode_t, int, cuDoubleComplex **, int,
    int *, int);
typedef cusolverStatus_t(CUSOLVERAPI *cpotrs_batched_signature)(
    cusolverDnHandle_t, cublasFillMode_t, int, int, cuComplex **, int,
    cuComplex **, int, int *, int);
typedef cusolverStatus_t(CUSOLVERAPI *zpotrs_batched_signature)(
    cusolverDnHandle_t, cublasFillMode_t, int, int, cuDoubleComplex **, int,
    cuDoubleComplex **, int, int *, int);

_Static_assert(_Generic(&cusolverDnCpotrf_bufferSize,
                        cpotrf_buffer_signature: 1, default: 0),
               "Cpotrf_bufferSize signature");
_Static_assert(_Generic(&cusolverDnZpotrf_bufferSize,
                        zpotrf_buffer_signature: 1, default: 0),
               "Zpotrf_bufferSize signature");
_Static_assert(_Generic(&cusolverDnCpotrf,
                        cpotrf_signature: 1, default: 0),
               "Cpotrf signature");
_Static_assert(_Generic(&cusolverDnZpotrf,
                        zpotrf_signature: 1, default: 0),
               "Zpotrf signature");
_Static_assert(_Generic(&cusolverDnCpotrs,
                        cpotrs_signature: 1, default: 0),
               "Cpotrs signature");
_Static_assert(_Generic(&cusolverDnZpotrs,
                        zpotrs_signature: 1, default: 0),
               "Zpotrs signature");
_Static_assert(_Generic(&cusolverDnCpotrfBatched,
                        cpotrf_batched_signature: 1, default: 0),
               "CpotrfBatched signature");
_Static_assert(_Generic(&cusolverDnZpotrfBatched,
                        zpotrf_batched_signature: 1, default: 0),
               "ZpotrfBatched signature");
_Static_assert(_Generic(&cusolverDnCpotrsBatched,
                        cpotrs_batched_signature: 1, default: 0),
               "CpotrsBatched signature");
_Static_assert(_Generic(&cusolverDnZpotrsBatched,
                        zpotrs_batched_signature: 1, default: 0),
               "ZpotrsBatched signature");
