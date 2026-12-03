#ifndef NVK_CUBLAS_TRSM_TYPED_ABI_H
#define NVK_CUBLAS_TRSM_TYPED_ABI_H

#include <stddef.h>
#include <stdint.h>

/* Matrix pointers may be direct device addresses or device-resident arrays. */
typedef struct nvk_cublas_trsm_params {
    uint64_t a_source;
    uint64_t b_source;
    uint64_t alpha_pointer;
    uint32_t m;
    uint32_t n;
    uint32_t lda;
    uint32_t ldb;
    uint32_t batch_count;
    uint32_t side;
    uint32_t uplo;
    uint32_t trans;
    uint32_t diag;
    uint32_t is_batched;
    uint32_t pointer_mode;
    uint32_t use_a;
    double alpha_real;
    double alpha_imag;
} nvk_cublas_trsm_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cublas_trsm_params) == 88,
              "typed cuBLAS TRSM kernel parameter size");
static_assert(alignof(nvk_cublas_trsm_params) == 8,
              "typed cuBLAS TRSM kernel parameter alignment");
#define NVK_CUBLAS_TRSM_ASSERT_OFFSET(field, value) \
    static_assert(offsetof(nvk_cublas_trsm_params, field) == value, \
                  "typed cuBLAS TRSM offset: " #field)
#else
_Static_assert(sizeof(nvk_cublas_trsm_params) == 88,
               "typed cuBLAS TRSM kernel parameter size");
_Static_assert(_Alignof(nvk_cublas_trsm_params) == 8,
               "typed cuBLAS TRSM kernel parameter alignment");
#define NVK_CUBLAS_TRSM_ASSERT_OFFSET(field, value) \
    _Static_assert(offsetof(nvk_cublas_trsm_params, field) == value, \
                   "typed cuBLAS TRSM offset: " #field)
#endif

NVK_CUBLAS_TRSM_ASSERT_OFFSET(a_source, 0);
NVK_CUBLAS_TRSM_ASSERT_OFFSET(b_source, 8);
NVK_CUBLAS_TRSM_ASSERT_OFFSET(alpha_pointer, 16);
NVK_CUBLAS_TRSM_ASSERT_OFFSET(m, 24);
NVK_CUBLAS_TRSM_ASSERT_OFFSET(batch_count, 40);
NVK_CUBLAS_TRSM_ASSERT_OFFSET(side, 44);
NVK_CUBLAS_TRSM_ASSERT_OFFSET(use_a, 68);
NVK_CUBLAS_TRSM_ASSERT_OFFSET(alpha_real, 72);
NVK_CUBLAS_TRSM_ASSERT_OFFSET(alpha_imag, 80);

#undef NVK_CUBLAS_TRSM_ASSERT_OFFSET

#endif
