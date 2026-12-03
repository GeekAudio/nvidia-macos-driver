#if defined(NVK_GESVD_USE_LOCAL_HEADER)
#include "../include/cusolverDn.h"
#else
#include <cusolverDn.h>
#endif

typedef cusolverStatus_t(CUSOLVERAPI *s_buffer_signature)(
    cusolverDnHandle_t, int, int, int *);
typedef cusolverStatus_t(CUSOLVERAPI *d_buffer_signature)(
    cusolverDnHandle_t, int, int, int *);
typedef cusolverStatus_t(CUSOLVERAPI *s_gesvd_signature)(
    cusolverDnHandle_t, signed char, signed char, int, int, float *, int,
    float *, float *, int, float *, int, float *, int, float *, int *);
typedef cusolverStatus_t(CUSOLVERAPI *d_gesvd_signature)(
    cusolverDnHandle_t, signed char, signed char, int, int, double *, int,
    double *, double *, int, double *, int, double *, int, double *, int *);

_Static_assert(_Generic(&cusolverDnSgesvd_bufferSize,
                        s_buffer_signature: 1, default: 0),
               "cusolverDnSgesvd_bufferSize ABI");
_Static_assert(_Generic(&cusolverDnDgesvd_bufferSize,
                        d_buffer_signature: 1, default: 0),
               "cusolverDnDgesvd_bufferSize ABI");
_Static_assert(_Generic(&cusolverDnSgesvd,
                        s_gesvd_signature: 1, default: 0),
               "cusolverDnSgesvd ABI");
_Static_assert(_Generic(&cusolverDnDgesvd,
                        d_gesvd_signature: 1, default: 0),
               "cusolverDnDgesvd ABI");
