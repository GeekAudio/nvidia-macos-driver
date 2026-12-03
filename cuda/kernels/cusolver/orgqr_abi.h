#ifndef NVK_CUSOLVER_ORGQR_ABI_H
#define NVK_CUSOLVER_ORGQR_ABI_H

#include <stddef.h>
#include <stdint.h>

typedef struct nvk_cusolver_orgqr_copy_params {
    uint64_t source;
    uint64_t destination;
    uint32_t rows;
    uint32_t columns;
    uint32_t lda;
    uint32_t reserved;
} nvk_cusolver_orgqr_copy_params;

typedef struct nvk_cusolver_orgqr_params {
    uint64_t a;
    uint64_t tau;
    uint64_t reflectors;
    uint64_t info;
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t lda;
} nvk_cusolver_orgqr_params;

#define NVK_CUSOLVER_ORGQR_THREADS 128u

#if defined(__cplusplus)
static_assert(sizeof(nvk_cusolver_orgqr_copy_params) == 32,
              "cuSOLVER reflector-copy ABI size");
static_assert(alignof(nvk_cusolver_orgqr_copy_params) == 8,
              "cuSOLVER reflector-copy ABI alignment");
static_assert(sizeof(nvk_cusolver_orgqr_params) == 48,
              "cuSOLVER orgqr ABI size");
static_assert(alignof(nvk_cusolver_orgqr_params) == 8,
              "cuSOLVER orgqr ABI alignment");
#else
_Static_assert(sizeof(nvk_cusolver_orgqr_copy_params) == 32,
               "cuSOLVER reflector-copy ABI size");
_Static_assert(_Alignof(nvk_cusolver_orgqr_copy_params) == 8,
               "cuSOLVER reflector-copy ABI alignment");
_Static_assert(sizeof(nvk_cusolver_orgqr_params) == 48,
               "cuSOLVER orgqr ABI size");
_Static_assert(_Alignof(nvk_cusolver_orgqr_params) == 8,
               "cuSOLVER orgqr ABI alignment");
#endif

#endif
