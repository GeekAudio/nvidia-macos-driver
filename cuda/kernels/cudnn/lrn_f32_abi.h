#ifndef NVK_CUDNN_LRN_F32_ABI_H
#define NVK_CUDNN_LRN_F32_ABI_H

#include <stddef.h>
#include <stdint.h>

#define NVK_CUDNN_LRN_BLOCK_SIZE 128u

enum nvk_cudnn_lrn_direction {
  NVK_CUDNN_LRN_FORWARD = 0,
  NVK_CUDNN_LRN_BACKWARD = 1
};

/* Private by-value ABI for rank-4 FP32 cross-channel LRN. All strides are
 * measured in elements and are independent for each tensor. */
typedef struct nvk_cudnn_lrn_params {
  uint64_t x;
  uint64_t y;
  uint64_t dy;
  uint64_t dx;

  uint32_t dimensions[4];
  uint32_t x_strides[4];
  uint32_t y_strides[4];
  uint32_t dy_strides[4];
  uint32_t dx_strides[4];

  uint32_t window;
  uint32_t direction;
  float alpha;
  float beta;
  float lrn_alpha;
  float lrn_beta;
  float lrn_k;
} nvk_cudnn_lrn_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cudnn_lrn_params) == 144,
              "cuDNN LRN parameter ABI size");
static_assert(alignof(nvk_cudnn_lrn_params) == 8,
              "cuDNN LRN parameter ABI alignment");
#else
_Static_assert(sizeof(nvk_cudnn_lrn_params) == 144,
               "cuDNN LRN parameter ABI size");
_Static_assert(_Alignof(nvk_cudnn_lrn_params) == 8,
               "cuDNN LRN parameter ABI alignment");
#endif

_Static_assert(offsetof(nvk_cudnn_lrn_params, dimensions) == 32,
               "cuDNN LRN parameter ABI offsets");
_Static_assert(offsetof(nvk_cudnn_lrn_params, x_strides) == 48,
               "cuDNN LRN parameter ABI offsets");
_Static_assert(offsetof(nvk_cudnn_lrn_params, y_strides) == 64,
               "cuDNN LRN parameter ABI offsets");
_Static_assert(offsetof(nvk_cudnn_lrn_params, dy_strides) == 80,
               "cuDNN LRN parameter ABI offsets");
_Static_assert(offsetof(nvk_cudnn_lrn_params, dx_strides) == 96,
               "cuDNN LRN parameter ABI offsets");
_Static_assert(offsetof(nvk_cudnn_lrn_params, window) == 112,
               "cuDNN LRN parameter ABI offsets");
_Static_assert(offsetof(nvk_cudnn_lrn_params, alpha) == 120,
               "cuDNN LRN parameter ABI offsets");

#endif
