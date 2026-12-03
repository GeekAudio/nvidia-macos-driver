#if defined(NVK_COMPLEX_LU_USE_LOCAL_HEADER)
#include "../include/cusolverDn.h"
#else
#include <cusolverDn.h>
#endif

typedef cusolverStatus_t(CUSOLVERAPI *c_buffer_signature)(
    cusolverDnHandle_t, int, int, cuComplex *, int, int *);
typedef cusolverStatus_t(CUSOLVERAPI *z_buffer_signature)(
    cusolverDnHandle_t, int, int, cuDoubleComplex *, int, int *);
typedef cusolverStatus_t(CUSOLVERAPI *c_getrf_signature)(
    cusolverDnHandle_t, int, int, cuComplex *, int, cuComplex *, int *, int *);
typedef cusolverStatus_t(CUSOLVERAPI *z_getrf_signature)(
    cusolverDnHandle_t, int, int, cuDoubleComplex *, int, cuDoubleComplex *, int *, int *);
typedef cusolverStatus_t(CUSOLVERAPI *c_getrs_signature)(
    cusolverDnHandle_t, cublasOperation_t, int, int, const cuComplex *, int,
    const int *, cuComplex *, int, int *);
typedef cusolverStatus_t(CUSOLVERAPI *z_getrs_signature)(
    cusolverDnHandle_t, cublasOperation_t, int, int, const cuDoubleComplex *, int,
    const int *, cuDoubleComplex *, int, int *);

_Static_assert(_Generic(&cusolverDnCgetrf_bufferSize,
                        c_buffer_signature: 1, default: 0),
               "cusolverDnCgetrf_bufferSize ABI");
_Static_assert(_Generic(&cusolverDnZgetrf_bufferSize,
                        z_buffer_signature: 1, default: 0),
               "cusolverDnZgetrf_bufferSize ABI");
_Static_assert(_Generic(&cusolverDnCgetrf,
                        c_getrf_signature: 1, default: 0),
               "cusolverDnCgetrf ABI");
_Static_assert(_Generic(&cusolverDnZgetrf,
                        z_getrf_signature: 1, default: 0),
               "cusolverDnZgetrf ABI");
_Static_assert(_Generic(&cusolverDnCgetrs,
                        c_getrs_signature: 1, default: 0),
               "cusolverDnCgetrs ABI");
_Static_assert(_Generic(&cusolverDnZgetrs,
                        z_getrs_signature: 1, default: 0),
               "cusolverDnZgetrs ABI");
