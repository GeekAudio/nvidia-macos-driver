#ifndef NVK_CUDNN_TRANSFORM_TENSOR_RANK5_ABI_H
#define NVK_CUDNN_TRANSFORM_TENSOR_RANK5_ABI_H

#include "transform_tensor_abi.h"

typedef struct nvk_cudnn_transform_tensor_rank5_params {
  uint64_t x;
  uint64_t y;
  uint32_t dimensions[5];
  uint32_t x_strides[5];
  uint32_t y_strides[5];
  uint32_t count;
  uint32_t storage_type;
  float alpha;
  float beta;
} nvk_cudnn_transform_tensor_rank5_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cudnn_transform_tensor_rank5_params) == 96,
              "cuDNN rank-5 transform-tensor ABI size");
static_assert(alignof(nvk_cudnn_transform_tensor_rank5_params) == 8,
              "cuDNN rank-5 transform-tensor ABI alignment");
#else
_Static_assert(sizeof(nvk_cudnn_transform_tensor_rank5_params) == 96,
               "cuDNN rank-5 transform-tensor ABI size");
_Static_assert(_Alignof(nvk_cudnn_transform_tensor_rank5_params) == 8,
               "cuDNN rank-5 transform-tensor ABI alignment");
#endif

_Static_assert(offsetof(nvk_cudnn_transform_tensor_rank5_params, dimensions) == 16,
               "cuDNN rank-5 transform-tensor dimensions offset");
_Static_assert(offsetof(nvk_cudnn_transform_tensor_rank5_params, x_strides) == 36,
               "cuDNN rank-5 transform-tensor x-strides offset");
_Static_assert(offsetof(nvk_cudnn_transform_tensor_rank5_params, y_strides) == 56,
               "cuDNN rank-5 transform-tensor y-strides offset");
_Static_assert(offsetof(nvk_cudnn_transform_tensor_rank5_params, count) == 76,
               "cuDNN rank-5 transform-tensor count offset");
_Static_assert(offsetof(nvk_cudnn_transform_tensor_rank5_params, alpha) == 84,
               "cuDNN rank-5 transform-tensor alpha offset");

#endif
