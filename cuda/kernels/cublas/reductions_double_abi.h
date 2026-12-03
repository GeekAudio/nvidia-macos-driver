#ifndef NVK_CUBLAS_REDUCTIONS_DOUBLE_ABI_H
#define NVK_CUBLAS_REDUCTIONS_DOUBLE_ABI_H

#include "reductions_abi.h"

typedef struct nvk_cublas_reduce_f64_partial_params {
    uint64_t x;
    uint64_t y;
    uint64_t partial_sums;
    uint64_t partial_scales;
    uint64_t partial_ssqs;
    uint32_t n;
    int32_t incx;
    int32_t incy;
    uint32_t mode;
} nvk_cublas_reduce_f64_partial_params;

typedef struct nvk_cublas_reduce_f64_final_params {
    uint64_t partial_sums;
    uint64_t partial_scales;
    uint64_t partial_ssqs;
    uint64_t result;
    uint32_t partial_count;
    uint32_t mode;
} nvk_cublas_reduce_f64_final_params;

#if defined(__cplusplus)
#define NVK_CUBLAS_REDUCE_F64_ASSERT(condition, message) static_assert(condition, message)
#define NVK_CUBLAS_REDUCE_F64_ALIGNOF(type) alignof(type)
#else
#define NVK_CUBLAS_REDUCE_F64_ASSERT(condition, message) _Static_assert(condition, message)
#define NVK_CUBLAS_REDUCE_F64_ALIGNOF(type) _Alignof(type)
#endif

NVK_CUBLAS_REDUCE_F64_ASSERT(sizeof(nvk_cublas_reduce_f64_partial_params) == 56,
                             "cuBLAS FP64 reduction partial ABI size");
NVK_CUBLAS_REDUCE_F64_ASSERT(NVK_CUBLAS_REDUCE_F64_ALIGNOF(
                                 nvk_cublas_reduce_f64_partial_params) == 8,
                             "cuBLAS FP64 reduction partial ABI alignment");
NVK_CUBLAS_REDUCE_F64_ASSERT(offsetof(nvk_cublas_reduce_f64_partial_params, x) == 0,
                             "cuBLAS FP64 reduction partial x offset");
NVK_CUBLAS_REDUCE_F64_ASSERT(offsetof(nvk_cublas_reduce_f64_partial_params,
                                     partial_sums) == 16,
                             "cuBLAS FP64 reduction partial sums offset");
NVK_CUBLAS_REDUCE_F64_ASSERT(offsetof(nvk_cublas_reduce_f64_partial_params, n) == 40,
                             "cuBLAS FP64 reduction partial n offset");
NVK_CUBLAS_REDUCE_F64_ASSERT(offsetof(nvk_cublas_reduce_f64_partial_params, mode) == 52,
                             "cuBLAS FP64 reduction partial mode offset");
NVK_CUBLAS_REDUCE_F64_ASSERT(sizeof(nvk_cublas_reduce_f64_final_params) == 40,
                             "cuBLAS FP64 reduction final ABI size");
NVK_CUBLAS_REDUCE_F64_ASSERT(NVK_CUBLAS_REDUCE_F64_ALIGNOF(
                                 nvk_cublas_reduce_f64_final_params) == 8,
                             "cuBLAS FP64 reduction final ABI alignment");
NVK_CUBLAS_REDUCE_F64_ASSERT(offsetof(nvk_cublas_reduce_f64_final_params, result) == 24,
                             "cuBLAS FP64 reduction final result offset");
NVK_CUBLAS_REDUCE_F64_ASSERT(offsetof(nvk_cublas_reduce_f64_final_params, mode) == 36,
                             "cuBLAS FP64 reduction final mode offset");

#undef NVK_CUBLAS_REDUCE_F64_ASSERT
#undef NVK_CUBLAS_REDUCE_F64_ALIGNOF

#endif
