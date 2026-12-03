#if defined(NVK_CUSOLVER_EIGEN_USE_LOCAL_HEADER)
#include "../include/cusolverDn.h"
#else
#include <cusolverDn.h>
#endif

typedef cusolverStatus_t(CUSOLVERAPI *s_buffer_signature)(
    cusolverDnHandle_t, cusolverEigMode_t, cublasFillMode_t, int,
    const float *, int, const float *, int *);
typedef cusolverStatus_t(CUSOLVERAPI *d_buffer_signature)(
    cusolverDnHandle_t, cusolverEigMode_t, cublasFillMode_t, int,
    const double *, int, const double *, int *);
typedef cusolverStatus_t(CUSOLVERAPI *c_buffer_signature)(
    cusolverDnHandle_t, cusolverEigMode_t, cublasFillMode_t, int,
    const cuComplex *, int, const float *, int *);
typedef cusolverStatus_t(CUSOLVERAPI *z_buffer_signature)(
    cusolverDnHandle_t, cusolverEigMode_t, cublasFillMode_t, int,
    const cuDoubleComplex *, int, const double *, int *);
typedef cusolverStatus_t(CUSOLVERAPI *s_apply_signature)(
    cusolverDnHandle_t, cusolverEigMode_t, cublasFillMode_t, int,
    float *, int, float *, float *, int, int *);
typedef cusolverStatus_t(CUSOLVERAPI *d_apply_signature)(
    cusolverDnHandle_t, cusolverEigMode_t, cublasFillMode_t, int,
    double *, int, double *, double *, int, int *);
typedef cusolverStatus_t(CUSOLVERAPI *c_apply_signature)(
    cusolverDnHandle_t, cusolverEigMode_t, cublasFillMode_t, int,
    cuComplex *, int, float *, cuComplex *, int, int *);
typedef cusolverStatus_t(CUSOLVERAPI *z_apply_signature)(
    cusolverDnHandle_t, cusolverEigMode_t, cublasFillMode_t, int,
    cuDoubleComplex *, int, double *, cuDoubleComplex *, int, int *);

_Static_assert(_Generic(&cusolverDnSsyevd_bufferSize,
                        s_buffer_signature: 1, default: 0),
               "cusolverDnSsyevd_bufferSize official ABI");
_Static_assert(_Generic(&cusolverDnDsyevd_bufferSize,
                        d_buffer_signature: 1, default: 0),
               "cusolverDnDsyevd_bufferSize official ABI");
_Static_assert(_Generic(&cusolverDnCheevd_bufferSize,
                        c_buffer_signature: 1, default: 0),
               "cusolverDnCheevd_bufferSize official ABI");
_Static_assert(_Generic(&cusolverDnZheevd_bufferSize,
                        z_buffer_signature: 1, default: 0),
               "cusolverDnZheevd_bufferSize official ABI");
_Static_assert(_Generic(&cusolverDnSsyevd,
                        s_apply_signature: 1, default: 0),
               "cusolverDnSsyevd official ABI");
_Static_assert(_Generic(&cusolverDnDsyevd,
                        d_apply_signature: 1, default: 0),
               "cusolverDnDsyevd official ABI");
_Static_assert(_Generic(&cusolverDnCheevd,
                        c_apply_signature: 1, default: 0),
               "cusolverDnCheevd official ABI");
_Static_assert(_Generic(&cusolverDnZheevd,
                        z_apply_signature: 1, default: 0),
               "cusolverDnZheevd official ABI");

typedef cusolverStatus_t(CUSOLVERAPI *x_buffer_signature)(
    cusolverDnHandle_t, cusolverDnParams_t, cusolverEigMode_t, cublasFillMode_t,
    int64_t, cudaDataType, const void *, int64_t, cudaDataType, const void *,
    cudaDataType, size_t *, size_t *);
typedef cusolverStatus_t(CUSOLVERAPI *x_apply_signature)(
    cusolverDnHandle_t, cusolverDnParams_t, cusolverEigMode_t, cublasFillMode_t,
    int64_t, cudaDataType, void *, int64_t, cudaDataType, void *,
    cudaDataType, void *, size_t, void *, size_t, int *);
_Static_assert(_Generic(&cusolverDnXsyevd_bufferSize,
                        x_buffer_signature: 1, default: 0),
               "cusolverDnXsyevd_bufferSize official ABI");
_Static_assert(_Generic(&cusolverDnXsyevd, x_apply_signature: 1, default: 0),
               "cusolverDnXsyevd official ABI");
