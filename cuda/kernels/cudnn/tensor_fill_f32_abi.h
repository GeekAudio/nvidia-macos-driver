#ifndef NVK_CUDNN_TENSOR_FILL_F32_ABI_H
#define NVK_CUDNN_TENSOR_FILL_F32_ABI_H

#include <stddef.h>
#include <stdint.h>

typedef struct nvk_cudnn_tensor_fill_f32_params {
    uint64_t y;
    uint32_t dimensions[5];
    uint32_t strides[5];
    uint32_t count;
    uint32_t rank;
    float value;
} nvk_cudnn_tensor_fill_f32_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cudnn_tensor_fill_f32_params) == 64,
              "cuDNN tensor-fill ABI size");
static_assert(alignof(nvk_cudnn_tensor_fill_f32_params) == 8,
              "cuDNN tensor-fill ABI alignment");
static_assert(offsetof(nvk_cudnn_tensor_fill_f32_params, count) == 48,
              "cuDNN tensor-fill ABI offset");
static_assert(offsetof(nvk_cudnn_tensor_fill_f32_params, value) == 56,
              "cuDNN tensor-fill ABI offset");
#else
_Static_assert(sizeof(nvk_cudnn_tensor_fill_f32_params) == 64,
               "cuDNN tensor-fill ABI size");
_Static_assert(_Alignof(nvk_cudnn_tensor_fill_f32_params) == 8,
               "cuDNN tensor-fill ABI alignment");
_Static_assert(offsetof(nvk_cudnn_tensor_fill_f32_params, count) == 48,
               "cuDNN tensor-fill ABI offset");
_Static_assert(offsetof(nvk_cudnn_tensor_fill_f32_params, value) == 56,
               "cuDNN tensor-fill ABI offset");
#endif

#endif
