#ifndef NVK_CUSOLVER_POTRI_ABI_H
#define NVK_CUSOLVER_POTRI_ABI_H

#include <stddef.h>
#include <stdint.h>

/* Column-major real POTRI launch packet; uplo is 0 for lower, 1 for upper. */
typedef struct nvk_cusolver_potri_params {
    uint64_t a;
    uint64_t workspace;
    uint64_t info;
    uint32_t n;
    uint32_t lda;
    uint32_t uplo;
    uint32_t reserved;
} nvk_cusolver_potri_params;

#define NVK_CUSOLVER_POTRI_THREADS 128u

#if defined(__cplusplus)
static_assert(sizeof(nvk_cusolver_potri_params) == 40,
              "cuSOLVER potri parameter ABI size");
static_assert(alignof(nvk_cusolver_potri_params) == 8,
              "cuSOLVER potri parameter ABI alignment");
static_assert(offsetof(nvk_cusolver_potri_params, n) == 24,
              "cuSOLVER potri ABI offset: n");
static_assert(offsetof(nvk_cusolver_potri_params, uplo) == 32,
              "cuSOLVER potri ABI offset: uplo");
static_assert(offsetof(nvk_cusolver_potri_params, reserved) == 36,
              "cuSOLVER potri ABI offset: reserved");
#else
_Static_assert(sizeof(nvk_cusolver_potri_params) == 40,
               "cuSOLVER potri parameter ABI size");
_Static_assert(_Alignof(nvk_cusolver_potri_params) == 8,
               "cuSOLVER potri parameter ABI alignment");
_Static_assert(offsetof(nvk_cusolver_potri_params, n) == 24,
               "cuSOLVER potri ABI offset: n");
_Static_assert(offsetof(nvk_cusolver_potri_params, reserved) == 36,
               "cuSOLVER potri ABI offset: reserved");
#endif

#endif
