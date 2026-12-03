#ifndef NVK_CUBLAS_REDUCTIONS_ABI_H
#define NVK_CUBLAS_REDUCTIONS_ABI_H

#include <stddef.h>
#include <stdint.h>

enum {
    NVK_CUBLAS_REDUCE_DOT = 0,
    NVK_CUBLAS_REDUCE_NRM2 = 1,
    NVK_CUBLAS_REDUCE_ASUM = 2,
    NVK_CUBLAS_REDUCE_BLOCK_SIZE = 128,
    NVK_CUBLAS_REDUCE_MAX_BLOCKS = 1024
};

typedef struct nvk_cublas_reduce_f32_partial_params {
    uint64_t x;
    uint64_t y;
    uint64_t partial_sums;
    uint64_t partial_scales;
    uint64_t partial_ssqs;
    uint32_t n;
    int32_t incx;
    int32_t incy;
    uint32_t mode;
} nvk_cublas_reduce_f32_partial_params;

typedef struct nvk_cublas_reduce_f32_final_params {
    uint64_t partial_sums;
    uint64_t partial_scales;
    uint64_t partial_ssqs;
    uint64_t result;
    uint32_t partial_count;
    uint32_t mode;
} nvk_cublas_reduce_f32_final_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cublas_reduce_f32_partial_params) == 56,
              "cuBLAS reduction partial ABI size");
static_assert(alignof(nvk_cublas_reduce_f32_partial_params) == 8,
              "cuBLAS reduction partial ABI alignment");
static_assert(sizeof(nvk_cublas_reduce_f32_final_params) == 40,
              "cuBLAS reduction final ABI size");
static_assert(alignof(nvk_cublas_reduce_f32_final_params) == 8,
              "cuBLAS reduction final ABI alignment");
#define NVK_CUBLAS_REDUCE_ASSERT_OFFSET(type, field, value) \
    static_assert(offsetof(type, field) == value, \
                  "cuBLAS reduction parameter ABI offset: " #field)
#else
_Static_assert(sizeof(nvk_cublas_reduce_f32_partial_params) == 56,
               "cuBLAS reduction partial ABI size");
_Static_assert(_Alignof(nvk_cublas_reduce_f32_partial_params) == 8,
               "cuBLAS reduction partial ABI alignment");
_Static_assert(sizeof(nvk_cublas_reduce_f32_final_params) == 40,
               "cuBLAS reduction final ABI size");
_Static_assert(_Alignof(nvk_cublas_reduce_f32_final_params) == 8,
               "cuBLAS reduction final ABI alignment");
#define NVK_CUBLAS_REDUCE_ASSERT_OFFSET(type, field, value) \
    _Static_assert(offsetof(type, field) == value, \
                   "cuBLAS reduction parameter ABI offset: " #field)
#endif

NVK_CUBLAS_REDUCE_ASSERT_OFFSET(nvk_cublas_reduce_f32_partial_params, x, 0);
NVK_CUBLAS_REDUCE_ASSERT_OFFSET(nvk_cublas_reduce_f32_partial_params, partial_sums, 16);
NVK_CUBLAS_REDUCE_ASSERT_OFFSET(nvk_cublas_reduce_f32_partial_params, n, 40);
NVK_CUBLAS_REDUCE_ASSERT_OFFSET(nvk_cublas_reduce_f32_partial_params, mode, 52);
NVK_CUBLAS_REDUCE_ASSERT_OFFSET(nvk_cublas_reduce_f32_final_params, result, 24);
NVK_CUBLAS_REDUCE_ASSERT_OFFSET(nvk_cublas_reduce_f32_final_params, mode, 36);

#undef NVK_CUBLAS_REDUCE_ASSERT_OFFSET

#endif
