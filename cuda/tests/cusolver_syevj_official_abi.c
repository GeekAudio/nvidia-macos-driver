#if defined(NVK_CUSOLVER_SYEVJ_USE_LOCAL_HEADER)
#include "../include/cusolverDn.h"
#else
#include <cusolverDn.h>
#endif

typedef cusolverStatus_t(CUSOLVERAPI *create_info_signature)(syevjInfo_t *);
typedef cusolverStatus_t(CUSOLVERAPI *destroy_info_signature)(syevjInfo_t);
typedef cusolverStatus_t(CUSOLVERAPI *set_tolerance_signature)(syevjInfo_t, double);
typedef cusolverStatus_t(CUSOLVERAPI *set_sweeps_signature)(syevjInfo_t, int);
typedef cusolverStatus_t(CUSOLVERAPI *set_sort_signature)(syevjInfo_t, int);
typedef cusolverStatus_t(CUSOLVERAPI *get_residual_signature)(
    cusolverDnHandle_t, syevjInfo_t, double *);
typedef cusolverStatus_t(CUSOLVERAPI *get_sweeps_signature)(
    cusolverDnHandle_t, syevjInfo_t, int *);

_Static_assert(_Generic(&cusolverDnCreateSyevjInfo,
                        create_info_signature: 1, default: 0),
               "CreateSyevjInfo ABI");
_Static_assert(_Generic(&cusolverDnDestroySyevjInfo,
                        destroy_info_signature: 1, default: 0),
               "DestroySyevjInfo ABI");
_Static_assert(_Generic(&cusolverDnXsyevjSetTolerance,
                        set_tolerance_signature: 1, default: 0),
               "XsyevjSetTolerance ABI");
_Static_assert(_Generic(&cusolverDnXsyevjSetMaxSweeps,
                        set_sweeps_signature: 1, default: 0),
               "XsyevjSetMaxSweeps ABI");
_Static_assert(_Generic(&cusolverDnXsyevjSetSortEig,
                        set_sort_signature: 1, default: 0),
               "XsyevjSetSortEig ABI");
_Static_assert(_Generic(&cusolverDnXsyevjGetResidual,
                        get_residual_signature: 1, default: 0),
               "XsyevjGetResidual ABI");
_Static_assert(_Generic(&cusolverDnXsyevjGetSweeps,
                        get_sweeps_signature: 1, default: 0),
               "XsyevjGetSweeps ABI");

#define DECLARE_TYPED(prefix, scalar, real_scalar) \
typedef cusolverStatus_t(CUSOLVERAPI *prefix##_buffer_signature)( \
    cusolverDnHandle_t, cusolverEigMode_t, cublasFillMode_t, int, \
    const scalar *, int, const real_scalar *, int *, syevjInfo_t); \
typedef cusolverStatus_t(CUSOLVERAPI *prefix##_apply_signature)( \
    cusolverDnHandle_t, cusolverEigMode_t, cublasFillMode_t, int, scalar *, \
    int, real_scalar *, scalar *, int, int *, syevjInfo_t); \
typedef cusolverStatus_t(CUSOLVERAPI *prefix##_batched_buffer_signature)( \
    cusolverDnHandle_t, cusolverEigMode_t, cublasFillMode_t, int, \
    const scalar *, int, const real_scalar *, int *, syevjInfo_t, int); \
typedef cusolverStatus_t(CUSOLVERAPI *prefix##_batched_apply_signature)( \
    cusolverDnHandle_t, cusolverEigMode_t, cublasFillMode_t, int, scalar *, \
    int, real_scalar *, scalar *, int, int *, syevjInfo_t, int)

DECLARE_TYPED(s, float, float);
DECLARE_TYPED(d, double, double);
DECLARE_TYPED(c, cuComplex, float);
DECLARE_TYPED(z, cuDoubleComplex, double);

#define ASSERT_TYPED(prefix, name) \
_Static_assert(_Generic(&cusolverDn##name##_bufferSize, \
                        prefix##_buffer_signature: 1, default: 0), \
               #name " bufferSize ABI"); \
_Static_assert(_Generic(&cusolverDn##name, \
                        prefix##_apply_signature: 1, default: 0), \
               #name " apply ABI"); \
_Static_assert(_Generic(&cusolverDn##name##Batched_bufferSize, \
                        prefix##_batched_buffer_signature: 1, default: 0), \
               #name " Batched bufferSize ABI"); \
_Static_assert(_Generic(&cusolverDn##name##Batched, \
                        prefix##_batched_apply_signature: 1, default: 0), \
               #name " Batched apply ABI")

ASSERT_TYPED(s, Ssyevj);
ASSERT_TYPED(d, Dsyevj);
ASSERT_TYPED(c, Cheevj);
ASSERT_TYPED(z, Zheevj);

typedef cusolverStatus_t(CUSOLVERAPI *x_buffer_signature)(
    cusolverDnHandle_t, cusolverDnParams_t, cusolverEigMode_t,
    cublasFillMode_t, int64_t, cudaDataType, const void *, int64_t,
    cudaDataType, const void *, cudaDataType, size_t *, size_t *, int64_t);
typedef cusolverStatus_t(CUSOLVERAPI *x_apply_signature)(
    cusolverDnHandle_t, cusolverDnParams_t, cusolverEigMode_t,
    cublasFillMode_t, int64_t, cudaDataType, void *, int64_t,
    cudaDataType, void *, cudaDataType, void *, size_t, void *, size_t,
    int *, int64_t);
_Static_assert(_Generic(&cusolverDnXsyevBatched_bufferSize,
                        x_buffer_signature: 1, default: 0),
               "XsyevBatched_bufferSize ABI");
_Static_assert(_Generic(&cusolverDnXsyevBatched,
                        x_apply_signature: 1, default: 0),
               "XsyevBatched ABI");
