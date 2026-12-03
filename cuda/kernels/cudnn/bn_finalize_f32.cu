#include "bn_finalize_f32_abi.h"

extern "C" __global__ void
nvk_cudnn_bn_finalize_statistics_inference_f32_v1(
    nvk_cudnn_bn_finalize_f32_params p) {
  const uint32_t channel =
      (uint32_t)blockIdx.x * (uint32_t)blockDim.x + (uint32_t)threadIdx.x;
  if (channel >= p.channels)
    return;

  const uint64_t parameter_offset =
      (uint64_t)channel * p.parameter_channel_stride;
  const float gamma = ((const float *)(uintptr_t)p.scale)[parameter_offset];
  const float beta = ((const float *)(uintptr_t)p.bias)[parameter_offset];
  const float mean =
      ((const float *)(uintptr_t)p.running_mean)[parameter_offset];
  const float variance =
      ((const float *)(uintptr_t)p.running_variance)[parameter_offset];
  const float variance_plus_epsilon = variance + p.epsilon;
  float standard_deviation;
  asm("sqrt.rn.f32 %0, %1;"
      : "=f"(standard_deviation)
      : "f"(variance_plus_epsilon));
  const float equivalent_scale = gamma / standard_deviation;

  const uint64_t equivalent_offset =
      (uint64_t)channel * p.equivalent_channel_stride;
  if (p.equivalent_scale)
    ((float *)(uintptr_t)p.equivalent_scale)[equivalent_offset] =
        equivalent_scale;
  if (p.equivalent_bias)
    ((float *)(uintptr_t)p.equivalent_bias)[equivalent_offset] =
        beta - mean * equivalent_scale;
}
