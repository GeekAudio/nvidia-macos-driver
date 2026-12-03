#ifndef NVK_CUBLAS_VECTORS_DOUBLE_ABI_H
#define NVK_CUBLAS_VECTORS_DOUBLE_ABI_H

#include "vectors_abi.h"

typedef struct nvk_cublas_vector_f64_host_params {
    uint64_t x;
    uint64_t y;
    uint32_t n;
    int32_t incx;
    int32_t incy;
    uint32_t operation;
    double scalar_value;
} nvk_cublas_vector_f64_host_params;

typedef struct nvk_cublas_vector_f64_device_params {
    uint64_t x;
    uint64_t y;
    uint64_t scalar_pointer;
    uint32_t n;
    int32_t incx;
    int32_t incy;
    uint32_t operation;
} nvk_cublas_vector_f64_device_params;

typedef struct nvk_cublas_gemv_f64_host_params {
    uint64_t a;
    uint64_t x;
    uint64_t y;
    uint32_t m;
    uint32_t n;
    uint32_t lda;
    int32_t incx;
    int32_t incy;
    uint32_t trans;
    double alpha_value;
    double beta_value;
} nvk_cublas_gemv_f64_host_params;

typedef struct nvk_cublas_gemv_f64_device_params {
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
} nvk_cublas_gemv_f64_device_params;

#if defined(__cplusplus)
#define NVK_CUBLAS_F64_ASSERT(condition, message) static_assert(condition, message)
#define NVK_CUBLAS_F64_ALIGNOF(type) alignof(type)
#else
#define NVK_CUBLAS_F64_ASSERT(condition, message) _Static_assert(condition, message)
#define NVK_CUBLAS_F64_ALIGNOF(type) _Alignof(type)
#endif

NVK_CUBLAS_F64_ASSERT(sizeof(nvk_cublas_vector_f64_host_params) == 40,
                      "cuBLAS FP64 host vector ABI size");
NVK_CUBLAS_F64_ASSERT(NVK_CUBLAS_F64_ALIGNOF(nvk_cublas_vector_f64_host_params) == 8,
                      "cuBLAS FP64 host vector ABI alignment");
NVK_CUBLAS_F64_ASSERT(offsetof(nvk_cublas_vector_f64_host_params, n) == 16,
                      "cuBLAS FP64 host vector n offset");
NVK_CUBLAS_F64_ASSERT(offsetof(nvk_cublas_vector_f64_host_params, scalar_value) == 32,
                      "cuBLAS FP64 host vector scalar offset");
NVK_CUBLAS_F64_ASSERT(sizeof(nvk_cublas_vector_f64_device_params) == 40,
                      "cuBLAS FP64 device vector ABI size");
NVK_CUBLAS_F64_ASSERT(NVK_CUBLAS_F64_ALIGNOF(nvk_cublas_vector_f64_device_params) == 8,
                      "cuBLAS FP64 device vector ABI alignment");
NVK_CUBLAS_F64_ASSERT(offsetof(nvk_cublas_vector_f64_device_params, scalar_pointer) == 16,
                      "cuBLAS FP64 device vector scalar offset");
NVK_CUBLAS_F64_ASSERT(offsetof(nvk_cublas_vector_f64_device_params, n) == 24,
                      "cuBLAS FP64 device vector n offset");
NVK_CUBLAS_F64_ASSERT(sizeof(nvk_cublas_gemv_f64_host_params) == 64,
                      "cuBLAS FP64 host GEMV ABI size");
NVK_CUBLAS_F64_ASSERT(NVK_CUBLAS_F64_ALIGNOF(nvk_cublas_gemv_f64_host_params) == 8,
                      "cuBLAS FP64 host GEMV ABI alignment");
NVK_CUBLAS_F64_ASSERT(offsetof(nvk_cublas_gemv_f64_host_params, m) == 24,
                      "cuBLAS FP64 host GEMV m offset");
NVK_CUBLAS_F64_ASSERT(offsetof(nvk_cublas_gemv_f64_host_params, trans) == 44,
                      "cuBLAS FP64 host GEMV trans offset");
NVK_CUBLAS_F64_ASSERT(offsetof(nvk_cublas_gemv_f64_host_params, alpha_value) == 48,
                      "cuBLAS FP64 host GEMV alpha offset");
NVK_CUBLAS_F64_ASSERT(offsetof(nvk_cublas_gemv_f64_host_params, beta_value) == 56,
                      "cuBLAS FP64 host GEMV beta offset");
NVK_CUBLAS_F64_ASSERT(sizeof(nvk_cublas_gemv_f64_device_params) == 64,
                      "cuBLAS FP64 device GEMV ABI size");
NVK_CUBLAS_F64_ASSERT(NVK_CUBLAS_F64_ALIGNOF(nvk_cublas_gemv_f64_device_params) == 8,
                      "cuBLAS FP64 device GEMV ABI alignment");
NVK_CUBLAS_F64_ASSERT(offsetof(nvk_cublas_gemv_f64_device_params, alpha_pointer) == 24,
                      "cuBLAS FP64 device GEMV alpha offset");
NVK_CUBLAS_F64_ASSERT(offsetof(nvk_cublas_gemv_f64_device_params, m) == 40,
                      "cuBLAS FP64 device GEMV m offset");
NVK_CUBLAS_F64_ASSERT(offsetof(nvk_cublas_gemv_f64_device_params, trans) == 60,
                      "cuBLAS FP64 device GEMV trans offset");

#undef NVK_CUBLAS_F64_ASSERT
#undef NVK_CUBLAS_F64_ALIGNOF

#endif
