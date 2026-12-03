#ifndef NVK_CUDNN_TRANSFORM_TENSOR_ABI_H
#define NVK_CUDNN_TRANSFORM_TENSOR_ABI_H

#include <stddef.h>
#include <stdint.h>

typedef struct nvk_cudnn_transform_tensor_params {
    uint64_t x;
    uint64_t y;
    uint32_t dimensions[4];
    uint32_t x_strides[4];
    uint32_t y_strides[4];
    uint32_t count;
    uint32_t storage_type;
    float alpha;
    float beta;
} nvk_cudnn_transform_tensor_params;

#ifdef __cplusplus
static_assert(sizeof(nvk_cudnn_transform_tensor_params) == 80,
              "cuDNN transform-tensor ABI size");
static_assert(alignof(nvk_cudnn_transform_tensor_params) == 8,
              "cuDNN transform-tensor ABI alignment");
static_assert(offsetof(nvk_cudnn_transform_tensor_params, count) == 64,
              "cuDNN transform-tensor ABI offset");
static_assert(offsetof(nvk_cudnn_transform_tensor_params, alpha) == 72,
              "cuDNN transform-tensor ABI offset");
#else
_Static_assert(sizeof(nvk_cudnn_transform_tensor_params) == 80,
               "cuDNN transform-tensor ABI size");
_Static_assert(_Alignof(nvk_cudnn_transform_tensor_params) == 8,
               "cuDNN transform-tensor ABI alignment");
_Static_assert(offsetof(nvk_cudnn_transform_tensor_params, count) == 64,
               "cuDNN transform-tensor ABI offset");
_Static_assert(offsetof(nvk_cudnn_transform_tensor_params, alpha) == 72,
               "cuDNN transform-tensor ABI offset");
#endif

#endif
