#ifndef NVK_CUSOLVER_GEQRF_ABI_H
#define NVK_CUSOLVER_GEQRF_ABI_H

#include <stddef.h>
#include <stdint.h>

/* By-value arguments for a column-major real Householder QR factorization. */
typedef struct nvk_cusolver_geqrf_params {
    uint64_t a;
    uint64_t tau;
    uint64_t info;
    uint32_t m;
    uint32_t n;
    uint32_t lda;
    uint32_t reserved;
} nvk_cusolver_geqrf_params;

#define NVK_CUSOLVER_GEQRF_THREADS 128u

#if defined(__cplusplus)
static_assert(sizeof(nvk_cusolver_geqrf_params) == 40,
              "cuSOLVER geqrf parameter ABI size");
static_assert(alignof(nvk_cusolver_geqrf_params) == 8,
              "cuSOLVER geqrf parameter ABI alignment");
static_assert(offsetof(nvk_cusolver_geqrf_params, m) == 24,
              "cuSOLVER geqrf ABI offset: m");
static_assert(offsetof(nvk_cusolver_geqrf_params, reserved) == 36,
              "cuSOLVER geqrf ABI offset: reserved");
#else
_Static_assert(sizeof(nvk_cusolver_geqrf_params) == 40,
               "cuSOLVER geqrf parameter ABI size");
_Static_assert(_Alignof(nvk_cusolver_geqrf_params) == 8,
               "cuSOLVER geqrf parameter ABI alignment");
_Static_assert(offsetof(nvk_cusolver_geqrf_params, m) == 24,
               "cuSOLVER geqrf ABI offset: m");
_Static_assert(offsetof(nvk_cusolver_geqrf_params, reserved) == 36,
               "cuSOLVER geqrf ABI offset: reserved");
#endif

#endif
