#ifndef NVK_CUSOLVER_LU_ABI_H
#define NVK_CUSOLVER_LU_ABI_H

#include <stddef.h>
#include <stdint.h>

/* By-value launch parameters for the real FP32/FP64 LU kernels. */
typedef struct nvk_cusolver_getrf_params {
    uint64_t a;
    uint64_t pivots;
    uint64_t info;
    uint32_t m;
    uint32_t n;
    uint32_t lda;
    uint32_t pivot64;
} nvk_cusolver_getrf_params;

typedef struct nvk_cusolver_getrs_params {
    uint64_t a;
    uint64_t pivots;
    uint64_t b;
    uint64_t info;
    uint32_t n;
    uint32_t nrhs;
    uint32_t lda;
    uint32_t ldb;
    uint32_t transpose;
    uint32_t pivot64;
} nvk_cusolver_getrs_params;

#define NVK_CUSOLVER_LU_THREADS 128u

#if defined(__cplusplus)
static_assert(sizeof(nvk_cusolver_getrf_params) == 40,
              "cuSOLVER getrf parameter ABI size");
static_assert(alignof(nvk_cusolver_getrf_params) == 8,
              "cuSOLVER getrf parameter ABI alignment");
static_assert(offsetof(nvk_cusolver_getrf_params, m) == 24,
              "cuSOLVER getrf ABI offset: m");
static_assert(offsetof(nvk_cusolver_getrf_params, pivot64) == 36,
              "cuSOLVER getrf ABI offset: pivot64");

static_assert(sizeof(nvk_cusolver_getrs_params) == 56,
              "cuSOLVER getrs parameter ABI size");
static_assert(alignof(nvk_cusolver_getrs_params) == 8,
              "cuSOLVER getrs parameter ABI alignment");
static_assert(offsetof(nvk_cusolver_getrs_params, n) == 32,
              "cuSOLVER getrs ABI offset: n");
static_assert(offsetof(nvk_cusolver_getrs_params, transpose) == 48,
              "cuSOLVER getrs ABI offset: transpose");
#else
_Static_assert(sizeof(nvk_cusolver_getrf_params) == 40,
               "cuSOLVER getrf parameter ABI size");
_Static_assert(_Alignof(nvk_cusolver_getrf_params) == 8,
               "cuSOLVER getrf parameter ABI alignment");
_Static_assert(offsetof(nvk_cusolver_getrf_params, pivot64) == 36,
               "cuSOLVER getrf ABI offset: pivot64");
_Static_assert(sizeof(nvk_cusolver_getrs_params) == 56,
               "cuSOLVER getrs parameter ABI size");
_Static_assert(_Alignof(nvk_cusolver_getrs_params) == 8,
               "cuSOLVER getrs parameter ABI alignment");
_Static_assert(offsetof(nvk_cusolver_getrs_params, pivot64) == 52,
               "cuSOLVER getrs ABI offset: pivot64");
#endif

#endif
