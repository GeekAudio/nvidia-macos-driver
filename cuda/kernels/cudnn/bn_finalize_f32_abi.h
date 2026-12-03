#ifndef NVK_CUDNN_BN_FINALIZE_F32_ABI_H
#define NVK_CUDNN_BN_FINALIZE_F32_ABI_H

#include <stdint.h>

#define NVK_CUDNN_BN_FINALIZE_F32_KERNEL \
  "nvk_cudnn_bn_finalize_statistics_inference_f32_v1"
#define NVK_CUDNN_BN_FINALIZE_F32_BLOCK_SIZE 128u

typedef struct {
  uint64_t scale;
  uint64_t bias;
  uint64_t running_mean;
  uint64_t running_variance;
  uint64_t equivalent_scale;
  uint64_t equivalent_bias;
  uint32_t channels;
  uint32_t parameter_channel_stride;
  uint32_t equivalent_channel_stride;
  float epsilon;
} nvk_cudnn_bn_finalize_f32_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cudnn_bn_finalize_f32_params) == 64,
              "BN finalize launch ABI");
#else
_Static_assert(sizeof(nvk_cudnn_bn_finalize_f32_params) == 64,
               "BN finalize launch ABI");
#endif

#endif
