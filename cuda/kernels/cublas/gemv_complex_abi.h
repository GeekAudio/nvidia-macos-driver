#ifndef NVK_CUBLAS_GEMV_COMPLEX_ABI_H
#define NVK_CUBLAS_GEMV_COMPLEX_ABI_H

#include <stddef.h>
#include <stdint.h>

typedef struct nvk_cublas_gemv_c32_params {
    uint64_t a;
    uint64_t x;
    uint64_t y;
    uint64_t alpha_pointer;
    uint64_t beta_pointer;
    uint32_t m;
    uint32_t n;
    uint32_t lda;
    int32_t incx;
    int32_t incy;
    uint32_t trans;
    uint32_t pointer_mode;
    uint32_t use_inputs;
    volatile float alpha_real;
    volatile float alpha_imag;
    volatile float beta_real;
    volatile float beta_imag;
} nvk_cublas_gemv_c32_params;

typedef struct nvk_cublas_gemv_c64_params {
    uint64_t a;
    uint64_t x;
    uint64_t y;
    uint64_t alpha_pointer;
    uint64_t beta_pointer;
    uint32_t m;
    uint32_t n;
    uint32_t lda;
    int32_t incx;
    int32_t incy;
    uint32_t trans;
    uint32_t pointer_mode;
    uint32_t use_inputs;
    volatile double alpha_real;
    volatile double alpha_imag;
    volatile double beta_real;
    volatile double beta_imag;
} nvk_cublas_gemv_c64_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cublas_gemv_c32_params) == 88,
              "cuBLAS complex FP32 GEMV ABI size");
static_assert(alignof(nvk_cublas_gemv_c32_params) == 8,
              "cuBLAS complex FP32 GEMV ABI alignment");
static_assert(offsetof(nvk_cublas_gemv_c32_params, m) == 40,
              "cuBLAS complex FP32 GEMV m offset");
static_assert(offsetof(nvk_cublas_gemv_c32_params, alpha_real) == 72,
              "cuBLAS complex FP32 GEMV scalar offset");
static_assert(sizeof(nvk_cublas_gemv_c64_params) == 104,
              "cuBLAS complex FP64 GEMV ABI size");
static_assert(alignof(nvk_cublas_gemv_c64_params) == 8,
              "cuBLAS complex FP64 GEMV ABI alignment");
static_assert(offsetof(nvk_cublas_gemv_c64_params, m) == 40,
              "cuBLAS complex FP64 GEMV m offset");
static_assert(offsetof(nvk_cublas_gemv_c64_params, alpha_real) == 72,
              "cuBLAS complex FP64 GEMV scalar offset");
#else
_Static_assert(sizeof(nvk_cublas_gemv_c32_params) == 88,
               "cuBLAS complex FP32 GEMV ABI size");
_Static_assert(_Alignof(nvk_cublas_gemv_c32_params) == 8,
               "cuBLAS complex FP32 GEMV ABI alignment");
_Static_assert(offsetof(nvk_cublas_gemv_c32_params, m) == 40,
               "cuBLAS complex FP32 GEMV m offset");
_Static_assert(offsetof(nvk_cublas_gemv_c32_params, alpha_real) == 72,
               "cuBLAS complex FP32 GEMV scalar offset");
_Static_assert(sizeof(nvk_cublas_gemv_c64_params) == 104,
               "cuBLAS complex FP64 GEMV ABI size");
_Static_assert(_Alignof(nvk_cublas_gemv_c64_params) == 8,
               "cuBLAS complex FP64 GEMV ABI alignment");
_Static_assert(offsetof(nvk_cublas_gemv_c64_params, m) == 40,
               "cuBLAS complex FP64 GEMV m offset");
_Static_assert(offsetof(nvk_cublas_gemv_c64_params, alpha_real) == 72,
               "cuBLAS complex FP64 GEMV scalar offset");
#endif

#endif
