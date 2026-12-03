#if defined(NVK_CUSOLVER_GESVDJ_USE_LOCAL_HEADER)
#include "../include/cusolverDn.h"
#else
#include <cusolverDn.h>
#endif

typedef cusolverStatus_t(CUSOLVERAPI *create_info_signature)(gesvdjInfo_t *);
typedef cusolverStatus_t(CUSOLVERAPI *destroy_info_signature)(gesvdjInfo_t);
typedef cusolverStatus_t(CUSOLVERAPI *set_tolerance_signature)(gesvdjInfo_t, double);
typedef cusolverStatus_t(CUSOLVERAPI *set_sweeps_signature)(gesvdjInfo_t, int);
typedef cusolverStatus_t(CUSOLVERAPI *set_sort_signature)(gesvdjInfo_t, int);
typedef cusolverStatus_t(CUSOLVERAPI *get_residual_signature)(
    cusolverDnHandle_t, gesvdjInfo_t, double *);
typedef cusolverStatus_t(CUSOLVERAPI *get_sweeps_signature)(
    cusolverDnHandle_t, gesvdjInfo_t, int *);

_Static_assert(_Generic(&cusolverDnCreateGesvdjInfo,
                        create_info_signature: 1, default: 0),
               "CreateGesvdjInfo ABI");
_Static_assert(_Generic(&cusolverDnDestroyGesvdjInfo,
                        destroy_info_signature: 1, default: 0),
               "DestroyGesvdjInfo ABI");
_Static_assert(_Generic(&cusolverDnXgesvdjSetTolerance,
                        set_tolerance_signature: 1, default: 0),
               "XgesvdjSetTolerance ABI");
_Static_assert(_Generic(&cusolverDnXgesvdjSetMaxSweeps,
                        set_sweeps_signature: 1, default: 0),
               "XgesvdjSetMaxSweeps ABI");
_Static_assert(_Generic(&cusolverDnXgesvdjSetSortEig,
                        set_sort_signature: 1, default: 0),
               "XgesvdjSetSortEig ABI");
_Static_assert(_Generic(&cusolverDnXgesvdjGetResidual,
                        get_residual_signature: 1, default: 0),
               "XgesvdjGetResidual ABI");
_Static_assert(_Generic(&cusolverDnXgesvdjGetSweeps,
                        get_sweeps_signature: 1, default: 0),
               "XgesvdjGetSweeps ABI");

#define DECLARE_TYPED(prefix, scalar, real_scalar) \
typedef cusolverStatus_t(CUSOLVERAPI *prefix##_buffer_signature)( \
    cusolverDnHandle_t, cusolverEigMode_t, int, int, int, const scalar *, int, \
    const real_scalar *, const scalar *, int, const scalar *, int, int *, gesvdjInfo_t); \
typedef cusolverStatus_t(CUSOLVERAPI *prefix##_apply_signature)( \
    cusolverDnHandle_t, cusolverEigMode_t, int, int, int, scalar *, int, real_scalar *, \
    scalar *, int, scalar *, int, scalar *, int, int *, gesvdjInfo_t); \
typedef cusolverStatus_t(CUSOLVERAPI *prefix##_batched_buffer_signature)( \
    cusolverDnHandle_t, cusolverEigMode_t, int, int, const scalar *, int, \
    const real_scalar *, const scalar *, int, const scalar *, int, int *, gesvdjInfo_t, int); \
typedef cusolverStatus_t(CUSOLVERAPI *prefix##_batched_apply_signature)( \
    cusolverDnHandle_t, cusolverEigMode_t, int, int, scalar *, int, real_scalar *, \
    scalar *, int, scalar *, int, scalar *, int, int *, gesvdjInfo_t, int)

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

ASSERT_TYPED(s, Sgesvdj);
ASSERT_TYPED(d, Dgesvdj);
ASSERT_TYPED(c, Cgesvdj);
ASSERT_TYPED(z, Zgesvdj);
