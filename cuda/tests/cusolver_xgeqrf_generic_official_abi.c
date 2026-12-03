#if defined(NVK_XGEQRF_USE_LOCAL_HEADER)
#include "../include/cusolverDn.h"
#else
#include <cusolverDn.h>
#endif

typedef cusolverStatus_t(CUSOLVERAPI *xgeqrf_buffer_signature)(
    cusolverDnHandle_t, cusolverDnParams_t, int64_t, int64_t, cudaDataType,
    const void *, int64_t, cudaDataType, const void *, cudaDataType,
    size_t *, size_t *);
typedef cusolverStatus_t(CUSOLVERAPI *xgeqrf_signature)(
    cusolverDnHandle_t, cusolverDnParams_t, int64_t, int64_t, cudaDataType,
    void *, int64_t, cudaDataType, void *, cudaDataType, void *, size_t,
    void *, size_t, int *);

_Static_assert(_Generic(&cusolverDnXgeqrf_bufferSize,
                        xgeqrf_buffer_signature: 1, default: 0),
               "cusolverDnXgeqrf_bufferSize ABI");
_Static_assert(_Generic(&cusolverDnXgeqrf,
                        xgeqrf_signature: 1, default: 0),
               "cusolverDnXgeqrf ABI");
