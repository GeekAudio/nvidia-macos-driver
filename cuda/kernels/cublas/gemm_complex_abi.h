#ifndef NVK_CUBLAS_GEMM_COMPLEX_ABI_H
#define NVK_CUBLAS_GEMM_COMPLEX_ABI_H

#include <stddef.h>
#include <stdint.h>

typedef struct nvk_cublas_gemm_c32_params {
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

    volatile float alpha_real;
    volatile float alpha_imag;
    volatile float beta_real;
    volatile float beta_imag;

    uint32_t pointer_mode;
    uint32_t read_inputs;
} nvk_cublas_gemm_c32_params;

typedef struct nvk_cublas_gemm_c64_params {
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

    volatile double alpha_real;
    volatile double alpha_imag;
    volatile double beta_real;
    volatile double beta_imag;

    uint32_t pointer_mode;
    uint32_t read_inputs;
} nvk_cublas_gemm_c64_params;

#if defined(__cplusplus)
#define NVK_CUBLAS_GEMM_COMPLEX_ASSERT(c, m) static_assert((c), m)
#define NVK_CUBLAS_GEMM_COMPLEX_ALIGNOF(t) alignof(t)
#else
#define NVK_CUBLAS_GEMM_COMPLEX_ASSERT(c, m) _Static_assert((c), m)
#define NVK_CUBLAS_GEMM_COMPLEX_ALIGNOF(t) _Alignof(t)
#endif

NVK_CUBLAS_GEMM_COMPLEX_ASSERT(sizeof(nvk_cublas_gemm_c32_params) == 144,
                               "cuBLAS complex FP32 GEMM ABI size");
NVK_CUBLAS_GEMM_COMPLEX_ASSERT(NVK_CUBLAS_GEMM_COMPLEX_ALIGNOF(nvk_cublas_gemm_c32_params) == 8,
                               "cuBLAS complex FP32 GEMM ABI alignment");
NVK_CUBLAS_GEMM_COMPLEX_ASSERT(offsetof(nvk_cublas_gemm_c32_params, batch_base) == 104,
                               "cuBLAS complex FP32 GEMM batch offset");
NVK_CUBLAS_GEMM_COMPLEX_ASSERT(offsetof(nvk_cublas_gemm_c32_params, alpha_real) == 120,
                               "cuBLAS complex FP32 GEMM alpha offset");
NVK_CUBLAS_GEMM_COMPLEX_ASSERT(offsetof(nvk_cublas_gemm_c32_params, pointer_mode) == 136,
                               "cuBLAS complex FP32 GEMM mode offset");

NVK_CUBLAS_GEMM_COMPLEX_ASSERT(sizeof(nvk_cublas_gemm_c64_params) == 160,
                               "cuBLAS complex FP64 GEMM ABI size");
NVK_CUBLAS_GEMM_COMPLEX_ASSERT(NVK_CUBLAS_GEMM_COMPLEX_ALIGNOF(nvk_cublas_gemm_c64_params) == 8,
                               "cuBLAS complex FP64 GEMM ABI alignment");
NVK_CUBLAS_GEMM_COMPLEX_ASSERT(offsetof(nvk_cublas_gemm_c64_params, batch_base) == 104,
                               "cuBLAS complex FP64 GEMM batch offset");
NVK_CUBLAS_GEMM_COMPLEX_ASSERT(offsetof(nvk_cublas_gemm_c64_params, alpha_real) == 120,
                               "cuBLAS complex FP64 GEMM alpha offset");
NVK_CUBLAS_GEMM_COMPLEX_ASSERT(offsetof(nvk_cublas_gemm_c64_params, pointer_mode) == 152,
                               "cuBLAS complex FP64 GEMM mode offset");

#undef NVK_CUBLAS_GEMM_COMPLEX_ASSERT
#undef NVK_CUBLAS_GEMM_COMPLEX_ALIGNOF

#endif
