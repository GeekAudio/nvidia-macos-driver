#ifndef NVK_CUSOLVER_GESVDJ_ABI_H
#define NVK_CUSOLVER_GESVDJ_ABI_H

#include <stddef.h>
#include <stdint.h>

/* One CTA per matrix. Batched SVD is a single launch with batch_size CTAs. */
typedef struct nvk_cusolver_gesvdj_params {
    uint64_t a;
    uint64_t s;
    uint64_t u;
    uint64_t v;
    uint64_t work;
    uint64_t info;
    uint64_t residual;
    uint64_t sweeps;
    uint64_t m;
    uint64_t n;
    uint64_t lda;
    uint64_t ldu;
    uint64_t ldv;
    uint64_t batch_size;
    uint64_t workspace_per_matrix;
    double tolerance;
    uint32_t max_sweeps;
    uint32_t vector_mode;
    uint32_t econ;
    uint32_t sort_values;
    uint32_t batched;
    uint32_t reserved[3];
} nvk_cusolver_gesvdj_params;

#define NVK_CUSOLVER_GESVDJ_THREADS 128u

#if defined(__cplusplus)
static_assert(sizeof(nvk_cusolver_gesvdj_params) == 160,
              "cuSOLVER gesvdj parameter ABI size");
static_assert(alignof(nvk_cusolver_gesvdj_params) == 8,
              "cuSOLVER gesvdj parameter ABI alignment");
static_assert(offsetof(nvk_cusolver_gesvdj_params, tolerance) == 120,
              "cuSOLVER gesvdj parameter ABI tolerance offset");
static_assert(offsetof(nvk_cusolver_gesvdj_params, batched) == 144,
              "cuSOLVER gesvdj parameter ABI batched offset");
#else
_Static_assert(sizeof(nvk_cusolver_gesvdj_params) == 160,
               "cuSOLVER gesvdj parameter ABI size");
_Static_assert(_Alignof(nvk_cusolver_gesvdj_params) == 8,
               "cuSOLVER gesvdj parameter ABI alignment");
_Static_assert(offsetof(nvk_cusolver_gesvdj_params, tolerance) == 120,
               "cuSOLVER gesvdj parameter ABI tolerance offset");
_Static_assert(offsetof(nvk_cusolver_gesvdj_params, batched) == 144,
               "cuSOLVER gesvdj parameter ABI batched offset");
#endif

#endif
