#ifndef NVK_CUSOLVER_GESVDA_ABI_H
#define NVK_CUSOLVER_GESVDA_ABI_H

#include <stddef.h>
#include <stdint.h>

/* One CTA handles one matrix from a column-major strided batch. */
typedef struct nvk_cusolver_gesvda_params {
    uint64_t a;
    uint64_t s;
    uint64_t u;
    uint64_t v;
    uint64_t work;
    uint64_t info;
    uint64_t residual;
    uint64_t stride_a;
    uint64_t stride_s;
    uint64_t stride_u;
    uint64_t stride_v;
    uint64_t workspace_per_batch;
    uint32_t m;
    uint32_t n;
    uint32_t rank;
    uint32_t lda;
    uint32_t ldu;
    uint32_t ldv;
    uint32_t batch_size;
    uint32_t jobz;
    uint32_t compute_residual;
} nvk_cusolver_gesvda_params;

#define NVK_CUSOLVER_GESVDA_THREADS 128u

#if defined(__cplusplus)
static_assert(sizeof(nvk_cusolver_gesvda_params) == 136,
              "cuSOLVER gesvda launch ABI size");
static_assert(alignof(nvk_cusolver_gesvda_params) == 8,
              "cuSOLVER gesvda launch ABI alignment");
static_assert(offsetof(nvk_cusolver_gesvda_params, m) == 96,
              "cuSOLVER gesvda launch ABI offset: m");
static_assert(offsetof(nvk_cusolver_gesvda_params, compute_residual) == 128,
              "cuSOLVER gesvda launch ABI offset: compute_residual");
#else
_Static_assert(sizeof(nvk_cusolver_gesvda_params) == 136,
               "cuSOLVER gesvda launch ABI size");
_Static_assert(_Alignof(nvk_cusolver_gesvda_params) == 8,
               "cuSOLVER gesvda launch ABI alignment");
_Static_assert(offsetof(nvk_cusolver_gesvda_params, m) == 96,
               "cuSOLVER gesvda launch ABI offset: m");
_Static_assert(offsetof(nvk_cusolver_gesvda_params, compute_residual) == 128,
               "cuSOLVER gesvda launch ABI offset: compute_residual");
#endif

#endif
