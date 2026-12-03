#ifndef NVK_CUBLAS_GEMM_DOUBLE_ABI_H
#define NVK_CUBLAS_GEMM_DOUBLE_ABI_H

#include <stddef.h>
#include <stdint.h>

/* One by-value launch parameter matching nvk_cublas_gemm_f64. */
typedef struct nvk_cublas_gemm_f64_params {
    uint64_t a;
    uint64_t b;
    uint64_t c;
    uint64_t alpha_pointer;
    uint64_t beta_pointer;

    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t lda;
    uint32_t ldb;
    uint32_t ldc;
    uint32_t op_a;
    uint32_t op_b;
    uint32_t batch_count;

    int64_t stride_a;
    int64_t stride_b;
    int64_t stride_c;

    uint64_t batch_base;
    uint64_t column_base;

    double alpha_value;
    volatile double beta_value;

    uint32_t pointer_mode;
    uint32_t read_inputs;
} nvk_cublas_gemm_f64_params;

#if defined(__cplusplus)
#define NVK_CUBLAS_GEMM_F64_ASSERT(c, m) static_assert((c), m)
#define NVK_CUBLAS_GEMM_F64_ALIGNOF(t) alignof(t)
#else
#define NVK_CUBLAS_GEMM_F64_ASSERT(c, m) _Static_assert((c), m)
#define NVK_CUBLAS_GEMM_F64_ALIGNOF(t) _Alignof(t)
#endif

NVK_CUBLAS_GEMM_F64_ASSERT(sizeof(nvk_cublas_gemm_f64_params) == 144,
                           "cuBLAS FP64 GEMM ABI size");
NVK_CUBLAS_GEMM_F64_ASSERT(NVK_CUBLAS_GEMM_F64_ALIGNOF(nvk_cublas_gemm_f64_params) == 8,
                           "cuBLAS FP64 GEMM ABI alignment");
NVK_CUBLAS_GEMM_F64_ASSERT(offsetof(nvk_cublas_gemm_f64_params, m) == 40,
                           "cuBLAS FP64 GEMM m offset");
NVK_CUBLAS_GEMM_F64_ASSERT(offsetof(nvk_cublas_gemm_f64_params, stride_a) == 80,
                           "cuBLAS FP64 GEMM stride offset");
NVK_CUBLAS_GEMM_F64_ASSERT(offsetof(nvk_cublas_gemm_f64_params, batch_base) == 104,
                           "cuBLAS FP64 GEMM batch base");
NVK_CUBLAS_GEMM_F64_ASSERT(offsetof(nvk_cublas_gemm_f64_params, alpha_value) == 120,
                           "cuBLAS FP64 GEMM alpha offset");
NVK_CUBLAS_GEMM_F64_ASSERT(offsetof(nvk_cublas_gemm_f64_params, pointer_mode) == 136,
                           "cuBLAS FP64 GEMM pointer mode offset");

#undef NVK_CUBLAS_GEMM_F64_ASSERT
#undef NVK_CUBLAS_GEMM_F64_ALIGNOF

#endif
