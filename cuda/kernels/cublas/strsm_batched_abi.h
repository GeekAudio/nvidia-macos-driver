#ifndef NVK_CUBLAS_STRSM_BATCHED_ABI_H
#define NVK_CUBLAS_STRSM_BATCHED_ABI_H

#include <stddef.h>
#include <stdint.h>

/* GPU-resident A/B pointer arrays are read by the kernel in stream order. */
typedef struct nvk_cublas_strsm_batched_params {
    uint64_t a_array;
    uint64_t b_array;
    uint32_t m;
    uint32_t n;
    uint32_t batch_count;
    uint32_t lda;
    uint32_t ldb;
    uint32_t side;
    uint32_t uplo;
    uint32_t trans;
    uint32_t diag;
    float alpha;
} nvk_cublas_strsm_batched_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cublas_strsm_batched_params) == 56,
              "cuBLAS STRSM batched ABI size");
static_assert(alignof(nvk_cublas_strsm_batched_params) == 8,
              "cuBLAS STRSM batched ABI alignment");
#define NVK_CUBLAS_STRSM_ASSERT_OFFSET(field, value) \
    static_assert(offsetof(nvk_cublas_strsm_batched_params, field) == value, \
                  "cuBLAS STRSM batched ABI offset: " #field)
#else
_Static_assert(sizeof(nvk_cublas_strsm_batched_params) == 56,
               "cuBLAS STRSM batched ABI size");
_Static_assert(_Alignof(nvk_cublas_strsm_batched_params) == 8,
               "cuBLAS STRSM batched ABI alignment");
#define NVK_CUBLAS_STRSM_ASSERT_OFFSET(field, value) \
    _Static_assert(offsetof(nvk_cublas_strsm_batched_params, field) == value, \
                   "cuBLAS STRSM batched ABI offset: " #field)
#endif

NVK_CUBLAS_STRSM_ASSERT_OFFSET(a_array, 0);
NVK_CUBLAS_STRSM_ASSERT_OFFSET(b_array, 8);
NVK_CUBLAS_STRSM_ASSERT_OFFSET(m, 16);
NVK_CUBLAS_STRSM_ASSERT_OFFSET(batch_count, 24);
NVK_CUBLAS_STRSM_ASSERT_OFFSET(lda, 28);
NVK_CUBLAS_STRSM_ASSERT_OFFSET(side, 36);
NVK_CUBLAS_STRSM_ASSERT_OFFSET(diag, 48);
NVK_CUBLAS_STRSM_ASSERT_OFFSET(alpha, 52);

#undef NVK_CUBLAS_STRSM_ASSERT_OFFSET

#endif
