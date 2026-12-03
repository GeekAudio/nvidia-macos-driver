#ifndef NVK_CUSOLVER_SYTRF_ABI_H
#define NVK_CUSOLVER_SYTRF_ABI_H

#include <stddef.h>
#include <stdint.h>

typedef struct nvk_cusolver_sytrf_params {
    uint64_t a;
    uint64_t ipiv;
    uint64_t info;
    uint32_t n;
    uint32_t lda;
    uint32_t upper;
    uint32_t pivoted;
} nvk_cusolver_sytrf_params;

#define NVK_CUSOLVER_SYTRF_THREADS 1u

#if defined(__cplusplus)
static_assert(sizeof(nvk_cusolver_sytrf_params) == 40,
              "cuSOLVER sytrf parameter ABI size");
static_assert(alignof(nvk_cusolver_sytrf_params) == 8,
              "cuSOLVER sytrf parameter ABI alignment");
static_assert(offsetof(nvk_cusolver_sytrf_params, n) == 24,
              "cuSOLVER sytrf ABI offset: n");
static_assert(offsetof(nvk_cusolver_sytrf_params, upper) == 32,
              "cuSOLVER sytrf ABI offset: upper");
#else
_Static_assert(sizeof(nvk_cusolver_sytrf_params) == 40,
               "cuSOLVER sytrf parameter ABI size");
_Static_assert(_Alignof(nvk_cusolver_sytrf_params) == 8,
               "cuSOLVER sytrf parameter ABI alignment");
_Static_assert(offsetof(nvk_cusolver_sytrf_params, n) == 24,
               "cuSOLVER sytrf ABI offset: n");
_Static_assert(offsetof(nvk_cusolver_sytrf_params, upper) == 32,
               "cuSOLVER sytrf ABI offset: upper");
#endif

#endif
