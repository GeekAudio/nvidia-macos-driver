#ifndef NVK_CUBLAS_LU_BATCHED_ABI_H
#define NVK_CUBLAS_LU_BATCHED_ABI_H

#include <stddef.h>
#include <stdint.h>

/* Aarray/Barray and pivots point to CUDA device-resident data. */
typedef struct nvk_cublas_lu_batched_params {
    uint64_t a_array;
    uint64_t b_array;
    uint64_t pivots;
    uint64_t info_array;
    uint32_t n;
    uint32_t nrhs;
    uint32_t batch_size;
    uint32_t lda;
    uint32_t ldb;
    uint32_t trans;
} nvk_cublas_lu_batched_params;

#define NVK_CUBLAS_LU_THREADS 128u

#if defined(__cplusplus)
static_assert(sizeof(nvk_cublas_lu_batched_params) == 56,
              "cuBLAS batched LU ABI size");
static_assert(alignof(nvk_cublas_lu_batched_params) == 8,
              "cuBLAS batched LU ABI alignment");
static_assert(offsetof(nvk_cublas_lu_batched_params, n) == 32,
              "cuBLAS batched LU ABI offset: n");
static_assert(offsetof(nvk_cublas_lu_batched_params, trans) == 52,
              "cuBLAS batched LU ABI offset: trans");
#else
_Static_assert(sizeof(nvk_cublas_lu_batched_params) == 56,
               "cuBLAS batched LU ABI size");
_Static_assert(_Alignof(nvk_cublas_lu_batched_params) == 8,
               "cuBLAS batched LU ABI alignment");
_Static_assert(offsetof(nvk_cublas_lu_batched_params, n) == 32,
               "cuBLAS batched LU ABI offset: n");
_Static_assert(offsetof(nvk_cublas_lu_batched_params, trans) == 52,
               "cuBLAS batched LU ABI offset: trans");
#endif

#endif
