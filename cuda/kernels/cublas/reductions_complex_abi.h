#ifndef NVK_CUBLAS_REDUCTIONS_COMPLEX_ABI_H
#define NVK_CUBLAS_REDUCTIONS_COMPLEX_ABI_H

#include <stddef.h>
#include <stdint.h>

typedef struct nvk_cublas_reduce_complex_partial_params {
    uint64_t x;
    uint64_t y;
    uint64_t partial_real;
    uint64_t partial_imag;
    uint32_t n;
    int32_t incx;
    int32_t incy;
    uint32_t conjugate_x;
} nvk_cublas_reduce_complex_partial_params;

typedef struct nvk_cublas_reduce_complex_final_params {
    uint64_t partial_real;
    uint64_t partial_imag;
    uint64_t result;
    uint32_t partial_count;
    uint32_t reserved;
} nvk_cublas_reduce_complex_final_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cublas_reduce_complex_partial_params) == 48,
              "cuBLAS complex reduction partial ABI size");
static_assert(alignof(nvk_cublas_reduce_complex_partial_params) == 8,
              "cuBLAS complex reduction partial ABI alignment");
static_assert(sizeof(nvk_cublas_reduce_complex_final_params) == 32,
              "cuBLAS complex reduction final ABI size");
static_assert(alignof(nvk_cublas_reduce_complex_final_params) == 8,
              "cuBLAS complex reduction final ABI alignment");
#define NVK_CUBLAS_REDUCE_COMPLEX_OFFSET(type, field, value) \
    static_assert(offsetof(type, field) == value, \
                  "cuBLAS complex reduction ABI offset: " #field)
#else
_Static_assert(sizeof(nvk_cublas_reduce_complex_partial_params) == 48,
               "cuBLAS complex reduction partial ABI size");
_Static_assert(_Alignof(nvk_cublas_reduce_complex_partial_params) == 8,
               "cuBLAS complex reduction partial ABI alignment");
_Static_assert(sizeof(nvk_cublas_reduce_complex_final_params) == 32,
               "cuBLAS complex reduction final ABI size");
_Static_assert(_Alignof(nvk_cublas_reduce_complex_final_params) == 8,
               "cuBLAS complex reduction final ABI alignment");
#define NVK_CUBLAS_REDUCE_COMPLEX_OFFSET(type, field, value) \
    _Static_assert(offsetof(type, field) == value, \
                   "cuBLAS complex reduction ABI offset: " #field)
#endif

NVK_CUBLAS_REDUCE_COMPLEX_OFFSET(nvk_cublas_reduce_complex_partial_params,
                                 partial_real, 16);
NVK_CUBLAS_REDUCE_COMPLEX_OFFSET(nvk_cublas_reduce_complex_partial_params,
                                 n, 32);
NVK_CUBLAS_REDUCE_COMPLEX_OFFSET(nvk_cublas_reduce_complex_partial_params,
                                 conjugate_x, 44);
NVK_CUBLAS_REDUCE_COMPLEX_OFFSET(nvk_cublas_reduce_complex_final_params,
                                 result, 16);
NVK_CUBLAS_REDUCE_COMPLEX_OFFSET(nvk_cublas_reduce_complex_final_params,
                                 partial_count, 24);

#undef NVK_CUBLAS_REDUCE_COMPLEX_OFFSET

#endif
