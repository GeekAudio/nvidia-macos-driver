#ifndef NVK_CUBLAS_GELS_BATCHED_ABI_H
#define NVK_CUBLAS_GELS_BATCHED_ABI_H

#include <stddef.h>
#include <stdint.h>

/* Device pointer tables, column-major A/C matrices, and optional device info. */
typedef struct nvk_cublas_gels_batched_params {
    uint64_t a_array;
    uint64_t c_array;
    uint64_t dev_info_array;
    uint32_t m;
    uint32_t n;
    uint32_t nrhs;
    uint32_t lda;
    uint32_t ldc;
    uint32_t batch_size;
} nvk_cublas_gels_batched_params;

#define NVK_CUBLAS_GELS_BATCHED_THREADS 128u

#if defined(__cplusplus)
static_assert(sizeof(nvk_cublas_gels_batched_params) == 48,
              "cuBLAS batched GELS parameter ABI size");
static_assert(alignof(nvk_cublas_gels_batched_params) == 8,
              "cuBLAS batched GELS parameter ABI alignment");
static_assert(offsetof(nvk_cublas_gels_batched_params, m) == 24,
              "cuBLAS batched GELS ABI offset: m");
static_assert(offsetof(nvk_cublas_gels_batched_params, batch_size) == 44,
              "cuBLAS batched GELS ABI offset: batch_size");
#else
_Static_assert(sizeof(nvk_cublas_gels_batched_params) == 48,
               "cuBLAS batched GELS parameter ABI size");
_Static_assert(_Alignof(nvk_cublas_gels_batched_params) == 8,
               "cuBLAS batched GELS parameter ABI alignment");
_Static_assert(offsetof(nvk_cublas_gels_batched_params, m) == 24,
               "cuBLAS batched GELS ABI offset: m");
_Static_assert(offsetof(nvk_cublas_gels_batched_params, batch_size) == 44,
               "cuBLAS batched GELS ABI offset: batch_size");
#endif

#endif
