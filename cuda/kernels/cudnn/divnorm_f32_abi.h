#ifndef NVK_CUDNN_DIVNORM_F32_ABI_H
#define NVK_CUDNN_DIVNORM_F32_ABI_H

#include <stddef.h>
#include <stdint.h>

#define NVK_CUDNN_DIVNORM_BLOCK_SIZE 128u
#define NVK_CUDNN_DIVNORM_MAX_ELEMENTS UINT64_C(0x80000000)

typedef struct nvk_cudnn_divnorm_params {
  uint64_t x;
  uint64_t means;
  uint64_t temp;
  uint64_t temp2;
  uint64_t y;
  uint64_t dy;
  uint64_t dx;
  uint64_t d_means;

  uint32_t dimensions[5];
  uint32_t x_strides[5];
  uint32_t y_strides[5];
  uint32_t dy_strides[5];
  uint32_t dx_strides[5];

  uint32_t rank;
  uint32_t window;
  uint32_t spatial_rank;
  uint32_t reserved;
  float output_alpha;
  float output_beta;
  float variance_scale;
  float lrn_beta;
  float lrn_k;
} nvk_cudnn_divnorm_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cudnn_divnorm_params) == 200,
              "cuDNN divisive normalization parameter ABI size");
static_assert(alignof(nvk_cudnn_divnorm_params) == 8,
              "cuDNN divisive normalization parameter ABI alignment");
#else
_Static_assert(sizeof(nvk_cudnn_divnorm_params) == 200,
               "cuDNN divisive normalization parameter ABI size");
_Static_assert(_Alignof(nvk_cudnn_divnorm_params) == 8,
               "cuDNN divisive normalization parameter ABI alignment");
#endif

_Static_assert(offsetof(nvk_cudnn_divnorm_params, dimensions) == 64,
               "cuDNN divisive normalization ABI offset");
_Static_assert(offsetof(nvk_cudnn_divnorm_params, x_strides) == 84,
               "cuDNN divisive normalization ABI offset");
_Static_assert(offsetof(nvk_cudnn_divnorm_params, y_strides) == 104,
               "cuDNN divisive normalization ABI offset");
_Static_assert(offsetof(nvk_cudnn_divnorm_params, dy_strides) == 124,
               "cuDNN divisive normalization ABI offset");
_Static_assert(offsetof(nvk_cudnn_divnorm_params, dx_strides) == 144,
               "cuDNN divisive normalization ABI offset");
_Static_assert(offsetof(nvk_cudnn_divnorm_params, rank) == 164,
               "cuDNN divisive normalization ABI offset");
_Static_assert(offsetof(nvk_cudnn_divnorm_params, output_alpha) == 180,
               "cuDNN divisive normalization ABI offset");

#endif
