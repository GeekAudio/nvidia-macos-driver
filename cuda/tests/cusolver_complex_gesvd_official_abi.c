/*
 * Prototype fixture transcribed from NVIDIA cuSOLVER Library 11.7+ API:
 * cusolverDnC/Zgesvd_bufferSize and cusolverDnC/Zgesvd. When built with
 * NVK_COMPLEX_GESVD_USE_LOCAL_HEADER unset, include the caller's CUDA SDK
 * header; define it to check the repository's exported declarations.
 */
#if defined(NVK_COMPLEX_GESVD_USE_LOCAL_HEADER)
#include "../include/cusolverDn.h"
#else
#include <cusolverDn.h>
#endif

#include "../kernels/cusolver/complex_gesvd_abi.h"

#include <stddef.h>

typedef cusolverStatus_t (*nvk_cgesvd_buffer_size_fn)(
    cusolverDnHandle_t, int, int, int *);
typedef cusolverStatus_t (*nvk_zgesvd_buffer_size_fn)(
    cusolverDnHandle_t, int, int, int *);
typedef cusolverStatus_t (*nvk_cgesvd_fn)(
    cusolverDnHandle_t, signed char, signed char, int, int, cuComplex *, int,
    float *, cuComplex *, int, cuComplex *, int, cuComplex *, int, float *,
    int *);
typedef cusolverStatus_t (*nvk_zgesvd_fn)(
    cusolverDnHandle_t, signed char, signed char, int, int, cuDoubleComplex *,
    int, double *, cuDoubleComplex *, int, cuDoubleComplex *, int,
    cuDoubleComplex *, int, double *, int *);

#define NVK_ASSERT_FUNCTION_TYPE(symbol, type) \
    _Static_assert(_Generic(&(symbol), type: 1, default: 0), \
                   #symbol " must match the cuSOLVER public ABI")

NVK_ASSERT_FUNCTION_TYPE(cusolverDnCgesvd_bufferSize,
                         nvk_cgesvd_buffer_size_fn);
NVK_ASSERT_FUNCTION_TYPE(cusolverDnZgesvd_bufferSize,
                         nvk_zgesvd_buffer_size_fn);
NVK_ASSERT_FUNCTION_TYPE(cusolverDnCgesvd, nvk_cgesvd_fn);
NVK_ASSERT_FUNCTION_TYPE(cusolverDnZgesvd, nvk_zgesvd_fn);

_Static_assert(sizeof(cuComplex) == 2 * sizeof(float),
               "cuComplex must be interleaved complex32");
_Static_assert(sizeof(cuDoubleComplex) == 2 * sizeof(double),
               "cuDoubleComplex must be interleaved complex64");
_Static_assert(sizeof(nvk_cusolver_complex_gesvd_params) == 88,
               "device launch parameter size");
_Static_assert(_Alignof(nvk_cusolver_complex_gesvd_params) == 8,
               "device launch parameter alignment");
_Static_assert(offsetof(nvk_cusolver_complex_gesvd_params, m) == 56,
               "device launch parameter pointer prefix");
_Static_assert(offsetof(nvk_cusolver_complex_gesvd_params, reserved) == 84,
               "device launch parameter tail");

int main(void) { return 0; }
