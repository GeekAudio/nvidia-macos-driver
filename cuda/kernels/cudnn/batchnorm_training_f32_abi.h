#ifndef NVK_CUDNN_BATCHNORM_TRAINING_F32_ABI_H
#define NVK_CUDNN_BATCHNORM_TRAINING_F32_ABI_H

#include <stdint.h>

#define NVK_CUDNN_BATCHNORM_BLOCK_SIZE 128u

typedef struct {
  uint64_t x, dy, output;
  uint64_t scale, bias_or_dscale, dbias;
  uint64_t running_mean, running_variance, saved_mean, saved_inverse;
  uint32_t dimensions[4];
  uint32_t x_stride[4], dy_stride[4], output_stride[4], parameter_stride[4];
  double epsilon, average_factor;
  float alpha_data, beta_data, alpha_parameter, beta_parameter;
  uint32_t spatial, backward;
} nvk_cudnn_bn_training_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cudnn_bn_training_params) == 200, "batchnorm training launch ABI");
#else
_Static_assert(sizeof(nvk_cudnn_bn_training_params) == 200, "batchnorm training launch ABI");
#endif

#endif
