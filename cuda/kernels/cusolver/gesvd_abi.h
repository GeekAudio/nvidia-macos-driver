#ifndef NVK_CUSOLVER_GESVD_ABI_H
#define NVK_CUSOLVER_GESVD_ABI_H

#include <stddef.h>
#include <stdint.h>

/* By-value launch arguments for the bounded real column-major SVD kernel. */
typedef struct nvk_cusolver_gesvd_params {
    uint64_t a;
    uint64_t s;
    uint64_t u;
    uint64_t vt;
    uint64_t work;
    uint64_t rwork;
    uint64_t info;
    uint32_t m;
    uint32_t n;
    uint32_t lda;
    uint32_t ldu;
    uint32_t ldvt;
    uint32_t jobu;
    uint32_t jobvt;
    uint32_t reserved;
} nvk_cusolver_gesvd_params;

#define NVK_CUSOLVER_GESVD_THREADS 128u
#define NVK_CUSOLVER_GESVD_MAX_M 32u
#define NVK_CUSOLVER_GESVD_MAX_N 16u
#define NVK_CUSOLVER_GESVD_MAX_SWEEPS 80u

#if defined(__cplusplus)
static_assert(sizeof(nvk_cusolver_gesvd_params) == 88,
              "cuSOLVER gesvd parameter ABI size");
static_assert(alignof(nvk_cusolver_gesvd_params) == 8,
              "cuSOLVER gesvd parameter ABI alignment");
static_assert(offsetof(nvk_cusolver_gesvd_params, m) == 56,
              "cuSOLVER gesvd ABI offset: m");
static_assert(offsetof(nvk_cusolver_gesvd_params, jobu) == 76,
              "cuSOLVER gesvd ABI offset: jobu");
static_assert(offsetof(nvk_cusolver_gesvd_params, reserved) == 84,
              "cuSOLVER gesvd ABI offset: reserved");
#else
_Static_assert(sizeof(nvk_cusolver_gesvd_params) == 88,
               "cuSOLVER gesvd parameter ABI size");
_Static_assert(_Alignof(nvk_cusolver_gesvd_params) == 8,
               "cuSOLVER gesvd parameter ABI alignment");
_Static_assert(offsetof(nvk_cusolver_gesvd_params, m) == 56,
               "cuSOLVER gesvd ABI offset: m");
_Static_assert(offsetof(nvk_cusolver_gesvd_params, jobu) == 76,
               "cuSOLVER gesvd ABI offset: jobu");
_Static_assert(offsetof(nvk_cusolver_gesvd_params, reserved) == 84,
               "cuSOLVER gesvd ABI offset: reserved");
#endif

#endif
