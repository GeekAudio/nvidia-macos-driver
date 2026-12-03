#ifndef NVK_CUSOLVER_ORMQR_ABI_H
#define NVK_CUSOLVER_ORMQR_ABI_H

#include <stddef.h>
#include <stdint.h>

/*
 * By-value launch packet for Sormqr/Dormqr. Pointers are device addresses;
 * side is 0 (left) or 1 (right), trans is 0 (N), 1 (T), or 2 (C).
 * info_value is zero for normal work and carries a signed devInfo value for
 * the same-stream status-only launch.
 */
typedef struct nvk_cusolver_ormqr_params {
    uint64_t a;
    uint64_t tau;
    uint64_t c;
    uint64_t info;
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t lda;
    uint32_t ldc;
    uint32_t side;
    uint32_t trans;
    uint32_t info_value;
} nvk_cusolver_ormqr_params;

#define NVK_CUSOLVER_ORMQR_THREADS 128u

#if defined(__cplusplus)
static_assert(sizeof(nvk_cusolver_ormqr_params) == 64,
              "cuSOLVER ormqr parameter ABI size");
static_assert(alignof(nvk_cusolver_ormqr_params) == 8,
              "cuSOLVER ormqr parameter ABI alignment");
static_assert(offsetof(nvk_cusolver_ormqr_params, m) == 32,
              "cuSOLVER ormqr ABI offset: m");
static_assert(offsetof(nvk_cusolver_ormqr_params, side) == 52,
              "cuSOLVER ormqr ABI offset: side");
static_assert(offsetof(nvk_cusolver_ormqr_params, info_value) == 60,
              "cuSOLVER ormqr ABI offset: info_value");
#else
_Static_assert(sizeof(nvk_cusolver_ormqr_params) == 64,
               "cuSOLVER ormqr parameter ABI size");
_Static_assert(_Alignof(nvk_cusolver_ormqr_params) == 8,
               "cuSOLVER ormqr parameter ABI alignment");
_Static_assert(offsetof(nvk_cusolver_ormqr_params, m) == 32,
               "cuSOLVER ormqr ABI offset: m");
_Static_assert(offsetof(nvk_cusolver_ormqr_params, side) == 52,
               "cuSOLVER ormqr ABI offset: side");
_Static_assert(offsetof(nvk_cusolver_ormqr_params, info_value) == 60,
               "cuSOLVER ormqr ABI offset: info_value");
#endif

#endif
