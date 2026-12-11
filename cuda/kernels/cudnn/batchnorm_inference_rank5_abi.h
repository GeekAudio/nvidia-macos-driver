#ifndef NVK_CUDNN_BATCHNORM_INFERENCE_RANK5_ABI_H
#define NVK_CUDNN_BATCHNORM_INFERENCE_RANK5_ABI_H

#include <stddef.h>
#include <stdint.h>

/* Rank-5 companion ABI. The original rank-4 entry points remain at 128 bytes. */
typedef struct {
  uint64_t x, y;
  uint64_t scale, bias, mean, variance;
  uint32_t dimensions[5];
  uint32_t x_stride[5], y_stride[5], parameter_stride[5];
  float alpha, beta, epsilon;
  uint32_t storage_type;
} nvk_cudnn_bn_inference_rank5_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cudnn_bn_inference_rank5_params) == 144,
              "batchnorm rank-5 launch ABI");
#else
_Static_assert(sizeof(nvk_cudnn_bn_inference_rank5_params) == 144,
               "batchnorm rank-5 launch ABI");
#endif

#endif
