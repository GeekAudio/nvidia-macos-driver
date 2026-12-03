#ifndef NVK_CUDNN_BATCHNORM_TRAINING_F32_ABI_H
#define NVK_CUDNN_BATCHNORM_TRAINING_F32_ABI_H

#include <stdint.h>

#define NVK_CUDNN_BATCHNORM_BLOCK_SIZE 128u

enum nvk_cudnn_bn_channel_stride {
  BN_SCALE_STRIDE, BN_BIAS_STRIDE, BN_SAVED_MEAN_STRIDE, BN_SAVED_INVERSE_STRIDE,
  BN_PREVIOUS_MEAN_STRIDE, BN_PREVIOUS_VARIANCE_STRIDE,
  BN_RUNNING_MEAN_STRIDE, BN_RUNNING_VARIANCE_STRIDE, BN_CHANNEL_STRIDE_COUNT,
  // Backward has no bias input or previous statistics.
  BN_DSCALE_STRIDE = BN_BIAS_STRIDE, BN_DBIAS_STRIDE = BN_PREVIOUS_MEAN_STRIDE
};

typedef struct {
  uint64_t x, dy, output;
  uint64_t scale, bias_or_dscale, dbias;
  uint64_t running_mean, running_variance, saved_mean, saved_inverse;
  uint64_t previous_mean, previous_variance;
  uint32_t dimensions[5];
  uint32_t x_stride[5], dy_stride[5], output_stride[5], parameter_stride[5];
  uint32_t channel_stride[BN_CHANNEL_STRIDE_COUNT];
  double epsilon, average_factor;
  float alpha_data, beta_data, alpha_parameter, beta_parameter;
  uint32_t spatial, backward;
  uint64_t runtime_error_state;
} nvk_cudnn_bn_training_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cudnn_bn_training_params) == 280, "batchnorm training launch ABI");
#else
_Static_assert(sizeof(nvk_cudnn_bn_training_params) == 280, "batchnorm training launch ABI");
#endif

#endif
