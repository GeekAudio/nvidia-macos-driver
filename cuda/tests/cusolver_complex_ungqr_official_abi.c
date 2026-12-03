#if defined(NVK_COMPLEX_UNGQR_USE_LOCAL_HEADER)
#include "../include/cusolverDn.h"
#else
#include <cusolverDn.h>
#endif

typedef cusolverStatus_t (CUSOLVERAPI *c_ungqr_buffer_signature)(
    cusolverDnHandle_t, int, int, int, const cuComplex *, int,
    const cuComplex *, int *);
typedef cusolverStatus_t (CUSOLVERAPI *z_ungqr_buffer_signature)(
    cusolverDnHandle_t, int, int, int, const cuDoubleComplex *, int,
    const cuDoubleComplex *, int *);
typedef cusolverStatus_t (CUSOLVERAPI *c_ungqr_signature)(
    cusolverDnHandle_t, int, int, int, cuComplex *, int,
    const cuComplex *, cuComplex *, int, int *);
typedef cusolverStatus_t (CUSOLVERAPI *z_ungqr_signature)(
    cusolverDnHandle_t, int, int, int, cuDoubleComplex *, int,
    const cuDoubleComplex *, cuDoubleComplex *, int, int *);

#if !defined(NVK_COMPLEX_UNGQR_USE_LOCAL_HEADER)
_Static_assert(CUSOLVER_VER_MAJOR == 11 && CUSOLVER_VER_MINOR == 7 &&
               CUSOLVER_VER_PATCH == 5 && CUSOLVER_VER_BUILD == 82,
               "expected staged official cuSOLVER 11.7.5.82 headers");
_Static_assert(CUDART_VERSION == 12090,
               "expected staged CUDA Toolkit 12.9 runtime headers");
#endif

_Static_assert(_Generic(&cusolverDnCungqr_bufferSize,
                        c_ungqr_buffer_signature: 1, default: 0),
               "cusolverDnCungqr_bufferSize official ABI");
_Static_assert(_Generic(&cusolverDnZungqr_bufferSize,
                        z_ungqr_buffer_signature: 1, default: 0),
               "cusolverDnZungqr_bufferSize official ABI");
_Static_assert(_Generic(&cusolverDnCungqr, c_ungqr_signature: 1, default: 0),
               "cusolverDnCungqr official ABI");
_Static_assert(_Generic(&cusolverDnZungqr, z_ungqr_signature: 1, default: 0),
               "cusolverDnZungqr official ABI");
