#ifndef NVK_CUDNN_ACTIVATION_F32_ABI_H
#define NVK_CUDNN_ACTIVATION_F32_ABI_H

#include <stddef.h>
#include <stdint.h>

#define NVK_CUDNN_ACTIVATION_BLOCK_SIZE 128u

enum nvk_cudnn_activation_direction {
  NVK_CUDNN_ACTIVATION_FORWARD = 0,
  NVK_CUDNN_ACTIVATION_BACKWARD = 1
};

typedef struct nvk_cudnn_activation_params {
  uint64_t x;
  uint64_t y;
  uint64_t dy;
  uint64_t dst;

  uint32_t dimensions[4];
  uint32_t x_strides[4];
  uint32_t y_strides[4];
  uint32_t dy_strides[4];
  uint32_t dst_strides[4];

  uint32_t direction;
  uint32_t nan_propagation;
  float alpha;
  float beta;
} nvk_cudnn_activation_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cudnn_activation_params) == 128,
              "cuDNN activation parameter ABI size");
static_assert(alignof(nvk_cudnn_activation_params) == 8,
              "cuDNN activation parameter ABI alignment");
#else
_Static_assert(sizeof(nvk_cudnn_activation_params) == 128,
               "cuDNN activation parameter ABI size");
_Static_assert(_Alignof(nvk_cudnn_activation_params) == 8,
               "cuDNN activation parameter ABI alignment");
#endif

_Static_assert(offsetof(nvk_cudnn_activation_params, dimensions) == 32,
               "cuDNN activation parameter ABI offsets");
_Static_assert(offsetof(nvk_cudnn_activation_params, x_strides) == 48,
               "cuDNN activation parameter ABI offsets");
_Static_assert(offsetof(nvk_cudnn_activation_params, y_strides) == 64,
               "cuDNN activation parameter ABI offsets");
_Static_assert(offsetof(nvk_cudnn_activation_params, dy_strides) == 80,
               "cuDNN activation parameter ABI offsets");
_Static_assert(offsetof(nvk_cudnn_activation_params, dst_strides) == 96,
               "cuDNN activation parameter ABI offsets");
_Static_assert(offsetof(nvk_cudnn_activation_params, direction) == 112,
               "cuDNN activation parameter ABI offsets");
_Static_assert(offsetof(nvk_cudnn_activation_params, alpha) == 120,
               "cuDNN activation parameter ABI offsets");

#endif
