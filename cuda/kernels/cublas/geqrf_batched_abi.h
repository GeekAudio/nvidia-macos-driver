#ifndef NVK_CUBLAS_GEQRF_BATCHED_ABI_H
#define NVK_CUBLAS_GEQRF_BATCHED_ABI_H

#include <stddef.h>
#include <stdint.h>

/* Device-resident pointer arrays plus a small-batch column-major QR shape. */
typedef struct nvk_cublas_geqrf_batched_params {
    uint64_t a_array;
    uint64_t tau_array;
    uint32_t m;
    uint32_t n;
    uint32_t lda;
    uint32_t batch_size;
} nvk_cublas_geqrf_batched_params;

#define NVK_CUBLAS_GEQRF_BATCHED_THREADS 128u

#if defined(__cplusplus)
static_assert(sizeof(nvk_cublas_geqrf_batched_params) == 32,
              "cuBLAS batched GEQRF parameter ABI size");
static_assert(alignof(nvk_cublas_geqrf_batched_params) == 8,
              "cuBLAS batched GEQRF parameter ABI alignment");
static_assert(offsetof(nvk_cublas_geqrf_batched_params, m) == 16,
              "cuBLAS batched GEQRF ABI offset: m");
static_assert(offsetof(nvk_cublas_geqrf_batched_params, batch_size) == 28,
              "cuBLAS batched GEQRF ABI offset: batch_size");
#else
_Static_assert(sizeof(nvk_cublas_geqrf_batched_params) == 32,
               "cuBLAS batched GEQRF parameter ABI size");
_Static_assert(_Alignof(nvk_cublas_geqrf_batched_params) == 8,
               "cuBLAS batched GEQRF parameter ABI alignment");
_Static_assert(offsetof(nvk_cublas_geqrf_batched_params, m) == 16,
               "cuBLAS batched GEQRF ABI offset: m");
_Static_assert(offsetof(nvk_cublas_geqrf_batched_params, batch_size) == 28,
               "cuBLAS batched GEQRF ABI offset: batch_size");
#endif

#endif
