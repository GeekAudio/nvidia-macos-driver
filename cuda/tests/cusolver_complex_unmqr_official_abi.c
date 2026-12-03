#if defined(NVK_COMPLEX_UNMQR_USE_LOCAL_HEADER)
#include "../include/cusolverDn.h"
#else
#include <cusolverDn.h>
#endif

typedef cusolverStatus_t(CUSOLVERAPI *c_buffer_signature)(
    cusolverDnHandle_t, cublasSideMode_t, cublasOperation_t,
    int, int, int, const cuComplex *, int, const cuComplex *,
    const cuComplex *, int, int *);
typedef cusolverStatus_t(CUSOLVERAPI *z_buffer_signature)(
    cusolverDnHandle_t, cublasSideMode_t, cublasOperation_t,
    int, int, int, const cuDoubleComplex *, int, const cuDoubleComplex *,
    const cuDoubleComplex *, int, int *);
typedef cusolverStatus_t(CUSOLVERAPI *c_apply_signature)(
    cusolverDnHandle_t, cublasSideMode_t, cublasOperation_t,
    int, int, int, const cuComplex *, int, const cuComplex *,
    cuComplex *, int, cuComplex *, int, int *);
typedef cusolverStatus_t(CUSOLVERAPI *z_apply_signature)(
    cusolverDnHandle_t, cublasSideMode_t, cublasOperation_t,
    int, int, int, const cuDoubleComplex *, int, const cuDoubleComplex *,
    cuDoubleComplex *, int, cuDoubleComplex *, int, int *);

_Static_assert(_Generic(&cusolverDnCunmqr_bufferSize,
                        c_buffer_signature: 1, default: 0),
               "cusolverDnCunmqr_bufferSize ABI");
_Static_assert(_Generic(&cusolverDnZunmqr_bufferSize,
                        z_buffer_signature: 1, default: 0),
               "cusolverDnZunmqr_bufferSize ABI");
_Static_assert(_Generic(&cusolverDnCunmqr,
                        c_apply_signature: 1, default: 0),
               "cusolverDnCunmqr ABI");
_Static_assert(_Generic(&cusolverDnZunmqr,
                        z_apply_signature: 1, default: 0),
               "cusolverDnZunmqr ABI");
