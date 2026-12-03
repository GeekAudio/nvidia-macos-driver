#ifndef NVK_CUSOLVER_COMPLEX_UNMQR_ABI_H
#define NVK_CUSOLVER_COMPLEX_UNMQR_ABI_H

#include <stddef.h>
#include <stdint.h>

/* By-value launch packet for C/Zunmqr. side: 0 left, 1 right;
 * trans: 0 N, 1 T, 2 C, matching cublasOperation_t. */
typedef struct nvk_cusolver_complex_unmqr_params {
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
} nvk_cusolver_complex_unmqr_params;

#define NVK_CUSOLVER_COMPLEX_UNMQR_THREADS 128u

#if defined(__cplusplus)
static_assert(sizeof(nvk_cusolver_complex_unmqr_params) == 64,
              "cuSOLVER complex unmqr parameter ABI size");
static_assert(alignof(nvk_cusolver_complex_unmqr_params) == 8,
              "cuSOLVER complex unmqr parameter ABI alignment");
static_assert(offsetof(nvk_cusolver_complex_unmqr_params, m) == 32,
              "cuSOLVER complex unmqr ABI offset: m");
static_assert(offsetof(nvk_cusolver_complex_unmqr_params, side) == 52,
              "cuSOLVER complex unmqr ABI offset: side");
static_assert(offsetof(nvk_cusolver_complex_unmqr_params, info_value) == 60,
              "cuSOLVER complex unmqr ABI offset: info_value");
#else
_Static_assert(sizeof(nvk_cusolver_complex_unmqr_params) == 64,
               "cuSOLVER complex unmqr parameter ABI size");
_Static_assert(_Alignof(nvk_cusolver_complex_unmqr_params) == 8,
               "cuSOLVER complex unmqr parameter ABI alignment");
_Static_assert(offsetof(nvk_cusolver_complex_unmqr_params, m) == 32,
               "cuSOLVER complex unmqr ABI offset: m");
_Static_assert(offsetof(nvk_cusolver_complex_unmqr_params, side) == 52,
               "cuSOLVER complex unmqr ABI offset: side");
_Static_assert(offsetof(nvk_cusolver_complex_unmqr_params, info_value) == 60,
               "cuSOLVER complex unmqr ABI offset: info_value");
#endif

#endif
