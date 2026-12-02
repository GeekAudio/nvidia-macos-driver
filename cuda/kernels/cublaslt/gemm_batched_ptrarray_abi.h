#ifndef NVK_CUBLAS_GEMM_BATCHED_PTRARRAY_ABI_H
#define NVK_CUBLAS_GEMM_BATCHED_PTRARRAY_ABI_H

#include <stddef.h>
#include <stdint.h>
#include "gemm_type_codes.h"

/* The three pointer arrays themselves live in device memory. Their elements
 * are 64-bit device addresses, read by the kernel in the selected stream. */
typedef struct nvk_cublas_gemm_batched_ptrarray_params {
    uint64_t a_array;
    uint64_t b_array;
    uint64_t c_array;

    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t batch_count;

    uint32_t lda;
    uint32_t ldb;
    uint32_t ldc;
    uint32_t op_a;
    uint32_t op_b;
    uint32_t input_type;
    uint32_t output_type;

    float alpha;
    float beta;
} nvk_cublas_gemm_batched_ptrarray_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cublas_gemm_batched_ptrarray_params) == 80,
              "cuBLAS batched pointer-array GEMM ABI size");
static_assert(alignof(nvk_cublas_gemm_batched_ptrarray_params) == 8,
              "cuBLAS batched pointer-array GEMM ABI alignment");
#define NVK_CUBLAS_BATCHED_ABI_ASSERT_OFFSET(field, value) \
    static_assert(offsetof(nvk_cublas_gemm_batched_ptrarray_params, field) == value, \
                  "cuBLAS batched pointer-array GEMM ABI offset: " #field)
#else
_Static_assert(sizeof(nvk_cublas_gemm_batched_ptrarray_params) == 80,
               "cuBLAS batched pointer-array GEMM ABI size");
_Static_assert(_Alignof(nvk_cublas_gemm_batched_ptrarray_params) == 8,
               "cuBLAS batched pointer-array GEMM ABI alignment");
#define NVK_CUBLAS_BATCHED_ABI_ASSERT_OFFSET(field, value) \
    _Static_assert(offsetof(nvk_cublas_gemm_batched_ptrarray_params, field) == value, \
                   "cuBLAS batched pointer-array GEMM ABI offset: " #field)
#endif

NVK_CUBLAS_BATCHED_ABI_ASSERT_OFFSET(a_array, 0);
NVK_CUBLAS_BATCHED_ABI_ASSERT_OFFSET(b_array, 8);
NVK_CUBLAS_BATCHED_ABI_ASSERT_OFFSET(c_array, 16);
NVK_CUBLAS_BATCHED_ABI_ASSERT_OFFSET(m, 24);
NVK_CUBLAS_BATCHED_ABI_ASSERT_OFFSET(batch_count, 36);
NVK_CUBLAS_BATCHED_ABI_ASSERT_OFFSET(lda, 40);
NVK_CUBLAS_BATCHED_ABI_ASSERT_OFFSET(input_type, 60);
NVK_CUBLAS_BATCHED_ABI_ASSERT_OFFSET(alpha, 68);
NVK_CUBLAS_BATCHED_ABI_ASSERT_OFFSET(beta, 72);

#undef NVK_CUBLAS_BATCHED_ABI_ASSERT_OFFSET

#endif
