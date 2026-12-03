#ifndef NVK_CUSOLVER_SYTRS_ABI_H
#define NVK_CUSOLVER_SYTRS_ABI_H

#include <stddef.h>
#include <stdint.h>

typedef struct nvk_cusolver_sytrs_params {
    uint64_t a;
    uint64_t b;
    uint64_t ipiv;
    uint64_t info;
    uint32_t n;
    uint32_t nrhs;
    uint32_t lda;
    uint32_t ldb;
    uint32_t upper;
    uint32_t reserved;
} nvk_cusolver_sytrs_params;

#define NVK_CUSOLVER_SYTRS_THREADS 128u

#if defined(__cplusplus)
static_assert(sizeof(nvk_cusolver_sytrs_params) == 56,
              "cuSOLVER sytrs parameter ABI size");
static_assert(alignof(nvk_cusolver_sytrs_params) == 8,
              "cuSOLVER sytrs parameter ABI alignment");
static_assert(offsetof(nvk_cusolver_sytrs_params, n) == 32,
              "cuSOLVER sytrs ABI offset: n");
static_assert(offsetof(nvk_cusolver_sytrs_params, upper) == 48,
              "cuSOLVER sytrs ABI offset: upper");
#else
_Static_assert(sizeof(nvk_cusolver_sytrs_params) == 56,
               "cuSOLVER sytrs parameter ABI size");
_Static_assert(_Alignof(nvk_cusolver_sytrs_params) == 8,
               "cuSOLVER sytrs parameter ABI alignment");
_Static_assert(offsetof(nvk_cusolver_sytrs_params, n) == 32,
               "cuSOLVER sytrs ABI offset: n");
_Static_assert(offsetof(nvk_cusolver_sytrs_params, upper) == 48,
               "cuSOLVER sytrs ABI offset: upper");
#endif

#endif
