#ifndef NVK_CUDNN_ACTIVATION_RANK5_ABI_H
#define NVK_CUDNN_ACTIVATION_RANK5_ABI_H

#include "activation_f32_abi.h"

typedef struct nvk_cudnn_activation_rank5_params {
  uint64_t x;
  uint64_t y;
  uint64_t dy;
  uint64_t dst;

  uint32_t dimensions[5];
  uint32_t x_strides[5];
  uint32_t y_strides[5];
  uint32_t dy_strides[5];
  uint32_t dst_strides[5];

  uint32_t direction;
  uint32_t nan_propagation;
  float alpha;
  float beta;
  uint32_t mode;
  float parameter;
  uint32_t storage_type;
} nvk_cudnn_activation_rank5_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cudnn_activation_rank5_params) == 160,
              "cuDNN rank-5 activation parameter ABI size");
static_assert(alignof(nvk_cudnn_activation_rank5_params) == 8,
              "cuDNN rank-5 activation parameter ABI alignment");
#else
_Static_assert(sizeof(nvk_cudnn_activation_rank5_params) == 160,
               "cuDNN rank-5 activation parameter ABI size");
_Static_assert(_Alignof(nvk_cudnn_activation_rank5_params) == 8,
               "cuDNN rank-5 activation parameter ABI alignment");
#endif

_Static_assert(offsetof(nvk_cudnn_activation_rank5_params, dimensions) == 32,
               "cuDNN rank-5 activation dimensions offset");
_Static_assert(offsetof(nvk_cudnn_activation_rank5_params, x_strides) == 52,
               "cuDNN rank-5 activation x-strides offset");
_Static_assert(offsetof(nvk_cudnn_activation_rank5_params, y_strides) == 72,
               "cuDNN rank-5 activation y-strides offset");
_Static_assert(offsetof(nvk_cudnn_activation_rank5_params, dy_strides) == 92,
               "cuDNN rank-5 activation dy-strides offset");
_Static_assert(offsetof(nvk_cudnn_activation_rank5_params, dst_strides) == 112,
               "cuDNN rank-5 activation dst-strides offset");
_Static_assert(offsetof(nvk_cudnn_activation_rank5_params, direction) == 132,
               "cuDNN rank-5 activation direction offset");
_Static_assert(offsetof(nvk_cudnn_activation_rank5_params, alpha) == 140,
               "cuDNN rank-5 activation alpha offset");
_Static_assert(offsetof(nvk_cudnn_activation_rank5_params, mode) == 148,
               "cuDNN rank-5 activation mode offset");
_Static_assert(offsetof(nvk_cudnn_activation_rank5_params, parameter) == 152,
               "cuDNN rank-5 activation coefficient offset");
_Static_assert(offsetof(nvk_cudnn_activation_rank5_params, storage_type) == 156,
               "cuDNN rank-5 activation storage type offset");

#endif
