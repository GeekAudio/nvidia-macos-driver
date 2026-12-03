#if defined(NVK_COMPLEX_GEQRF_USE_LOCAL_HEADER)
#include "../include/cusolverDn.h"
#else
#include <cusolverDn.h>
#endif

typedef cusolverStatus_t(CUSOLVERAPI *c_buffer_signature)(
    cusolverDnHandle_t, int, int, cuComplex *, int, int *);
typedef cusolverStatus_t(CUSOLVERAPI *z_buffer_signature)(
    cusolverDnHandle_t, int, int, cuDoubleComplex *, int, int *);
typedef cusolverStatus_t(CUSOLVERAPI *c_geqrf_signature)(
    cusolverDnHandle_t, int, int, cuComplex *, int, cuComplex *,
    cuComplex *, int, int *);
typedef cusolverStatus_t(CUSOLVERAPI *z_geqrf_signature)(
    cusolverDnHandle_t, int, int, cuDoubleComplex *, int, cuDoubleComplex *,
    cuDoubleComplex *, int, int *);
typedef cusolverStatus_t(CUSOLVERAPI *x_buffer_signature)(
    cusolverDnHandle_t, cusolverDnParams_t, int64_t, int64_t, cudaDataType,
    const void *, int64_t, cudaDataType, const void *, cudaDataType,
    size_t *, size_t *);
typedef cusolverStatus_t(CUSOLVERAPI *x_geqrf_signature)(
    cusolverDnHandle_t, cusolverDnParams_t, int64_t, int64_t, cudaDataType,
    void *, int64_t, cudaDataType, void *, cudaDataType, void *, size_t,
    void *, size_t, int *);

_Static_assert(_Generic(&cusolverDnCgeqrf_bufferSize,
                        c_buffer_signature: 1, default: 0),
               "cusolverDnCgeqrf_bufferSize ABI");
_Static_assert(_Generic(&cusolverDnZgeqrf_bufferSize,
                        z_buffer_signature: 1, default: 0),
               "cusolverDnZgeqrf_bufferSize ABI");
_Static_assert(_Generic(&cusolverDnCgeqrf,
                        c_geqrf_signature: 1, default: 0),
               "cusolverDnCgeqrf ABI");
_Static_assert(_Generic(&cusolverDnZgeqrf,
                        z_geqrf_signature: 1, default: 0),
               "cusolverDnZgeqrf ABI");
_Static_assert(_Generic(&cusolverDnXgeqrf_bufferSize,
                        x_buffer_signature: 1, default: 0),
               "cusolverDnXgeqrf_bufferSize ABI");
_Static_assert(_Generic(&cusolverDnXgeqrf,
                        x_geqrf_signature: 1, default: 0),
               "cusolverDnXgeqrf ABI");
