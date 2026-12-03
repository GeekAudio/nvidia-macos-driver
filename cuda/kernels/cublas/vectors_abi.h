#ifndef NVK_CUBLAS_VECTORS_ABI_H
#define NVK_CUBLAS_VECTORS_ABI_H

#include <stddef.h>
#include <stdint.h>

enum {
    NVK_CUBLAS_VECTOR_AXPY = 0,
    NVK_CUBLAS_VECTOR_SCAL = 1,
    NVK_CUBLAS_POINTER_HOST = 0,
    NVK_CUBLAS_POINTER_DEVICE = 1
};

/* Keep host scalar values and device scalar addresses in different entries.
 * This avoids a generic-address-space load between local and global memory. */
typedef struct nvk_cublas_vector_f32_host_params {
    uint64_t x;
    uint64_t y;
    uint32_t n;
    int32_t incx;
    int32_t incy;
    uint32_t operation;
    float scalar_value;
} nvk_cublas_vector_f32_host_params;

typedef struct nvk_cublas_vector_f32_device_params {
    uint64_t x;
    uint64_t y;
    uint64_t scalar_pointer;
    uint32_t n;
    int32_t incx;
    int32_t incy;
    uint32_t operation;
} nvk_cublas_vector_f32_device_params;

typedef struct nvk_cublas_gemv_f32_host_params {
    uint64_t a;
    uint64_t x;
    uint64_t y;
    uint32_t m;
    uint32_t n;
    uint32_t lda;
    int32_t incx;
    int32_t incy;
    uint32_t trans;
    float alpha_value;
    float beta_value;
} nvk_cublas_gemv_f32_host_params;

typedef struct nvk_cublas_gemv_f32_device_params {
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
} nvk_cublas_gemv_f32_device_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cublas_vector_f32_host_params) == 40,
              "cuBLAS host vector parameter ABI size");
static_assert(alignof(nvk_cublas_vector_f32_host_params) == 8,
              "cuBLAS host vector parameter ABI alignment");
static_assert(sizeof(nvk_cublas_vector_f32_device_params) == 40,
              "cuBLAS device vector parameter ABI size");
static_assert(alignof(nvk_cublas_vector_f32_device_params) == 8,
              "cuBLAS device vector parameter ABI alignment");
static_assert(sizeof(nvk_cublas_gemv_f32_host_params) == 56,
              "cuBLAS host GEMV parameter ABI size");
static_assert(alignof(nvk_cublas_gemv_f32_host_params) == 8,
              "cuBLAS host GEMV parameter ABI alignment");
static_assert(sizeof(nvk_cublas_gemv_f32_device_params) == 64,
              "cuBLAS device GEMV parameter ABI size");
static_assert(alignof(nvk_cublas_gemv_f32_device_params) == 8,
              "cuBLAS device GEMV parameter ABI alignment");
#define NVK_CUBLAS_ABI_ASSERT_OFFSET(type, field, value) \
    static_assert(offsetof(type, field) == value, \
                  "cuBLAS parameter ABI offset: " #field)
#else
_Static_assert(sizeof(nvk_cublas_vector_f32_host_params) == 40,
               "cuBLAS host vector parameter ABI size");
_Static_assert(_Alignof(nvk_cublas_vector_f32_host_params) == 8,
               "cuBLAS host vector parameter ABI alignment");
_Static_assert(sizeof(nvk_cublas_vector_f32_device_params) == 40,
               "cuBLAS device vector parameter ABI size");
_Static_assert(_Alignof(nvk_cublas_vector_f32_device_params) == 8,
               "cuBLAS device vector parameter ABI alignment");
_Static_assert(sizeof(nvk_cublas_gemv_f32_host_params) == 56,
               "cuBLAS host GEMV parameter ABI size");
_Static_assert(_Alignof(nvk_cublas_gemv_f32_host_params) == 8,
               "cuBLAS host GEMV parameter ABI alignment");
_Static_assert(sizeof(nvk_cublas_gemv_f32_device_params) == 64,
               "cuBLAS device GEMV parameter ABI size");
_Static_assert(_Alignof(nvk_cublas_gemv_f32_device_params) == 8,
               "cuBLAS device GEMV parameter ABI alignment");
#define NVK_CUBLAS_ABI_ASSERT_OFFSET(type, field, value) \
    _Static_assert(offsetof(type, field) == value, \
                   "cuBLAS parameter ABI offset: " #field)
#endif

NVK_CUBLAS_ABI_ASSERT_OFFSET(nvk_cublas_vector_f32_host_params, x, 0);
NVK_CUBLAS_ABI_ASSERT_OFFSET(nvk_cublas_vector_f32_host_params, n, 16);
NVK_CUBLAS_ABI_ASSERT_OFFSET(nvk_cublas_vector_f32_host_params, scalar_value, 32);
NVK_CUBLAS_ABI_ASSERT_OFFSET(nvk_cublas_vector_f32_device_params, scalar_pointer, 16);
NVK_CUBLAS_ABI_ASSERT_OFFSET(nvk_cublas_vector_f32_device_params, n, 24);
NVK_CUBLAS_ABI_ASSERT_OFFSET(nvk_cublas_gemv_f32_host_params, a, 0);
NVK_CUBLAS_ABI_ASSERT_OFFSET(nvk_cublas_gemv_f32_host_params, m, 24);
NVK_CUBLAS_ABI_ASSERT_OFFSET(nvk_cublas_gemv_f32_host_params, trans, 44);
NVK_CUBLAS_ABI_ASSERT_OFFSET(nvk_cublas_gemv_f32_host_params, alpha_value, 48);
NVK_CUBLAS_ABI_ASSERT_OFFSET(nvk_cublas_gemv_f32_device_params, alpha_pointer, 24);
NVK_CUBLAS_ABI_ASSERT_OFFSET(nvk_cublas_gemv_f32_device_params, m, 40);
NVK_CUBLAS_ABI_ASSERT_OFFSET(nvk_cublas_gemv_f32_device_params, trans, 60);

#undef NVK_CUBLAS_ABI_ASSERT_OFFSET

#endif
