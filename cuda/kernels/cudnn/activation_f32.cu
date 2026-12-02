#include "activation_f32_abi.h"

#include <stdint.h>

extern "C" __global__ void
nvk_cudnn_activation_f32(nvk_cudnn_activation_params args) {
  const nvk_cudnn_activation_params *params = &args;
  const uint64_t count = (uint64_t)params->dimensions[0] *
                         params->dimensions[1] * params->dimensions[2] *
                         params->dimensions[3];
  const uint64_t index = (uint64_t)blockIdx.x * (uint64_t)blockDim.x +
                         (uint64_t)threadIdx.x;
  if (index >= count)
    return;

  const uint32_t width = params->dimensions[3];
  const uint32_t height = params->dimensions[2];
  const uint32_t channels = params->dimensions[1];
  uint64_t remaining = index;
  const uint32_t w = (uint32_t)(remaining % width);
  remaining /= width;
  const uint32_t h = (uint32_t)(remaining % height);
  remaining /= height;
  const uint32_t c = (uint32_t)(remaining % channels);
  const uint32_t n = (uint32_t)(remaining / channels);

  const uint64_t x_offset = (uint64_t)n * params->x_strides[0] +
                            (uint64_t)c * params->x_strides[1] +
                            (uint64_t)h * params->x_strides[2] +
                            (uint64_t)w * params->x_strides[3];
  const uint64_t dst_offset = (uint64_t)n * params->dst_strides[0] +
                              (uint64_t)c * params->dst_strides[1] +
                              (uint64_t)h * params->dst_strides[2] +
                              (uint64_t)w * params->dst_strides[3];
  const float *x = (const float *)(uintptr_t)params->x;
  float *dst = (float *)(uintptr_t)params->dst;
  float result;

  if (params->direction == NVK_CUDNN_ACTIVATION_FORWARD) {
    const float input = x[x_offset];
    float activated;
    if (input != input)
      activated = params->nan_propagation ? input : 0.0f;
    else
      activated = input > 0.0f ? input : 0.0f;

    const float old_output = params->beta == 0.0f ? 0.0f
                                                  : params->beta * dst[dst_offset];
    result = params->alpha * activated + old_output;
  } else {
    const uint64_t dy_offset = (uint64_t)n * params->dy_strides[0] +
                               (uint64_t)c * params->dy_strides[1] +
                               (uint64_t)h * params->dy_strides[2] +
                               (uint64_t)w * params->dy_strides[3];
    const float input = x[x_offset];
    const float *dy = (const float *)(uintptr_t)params->dy;
    float gradient;
    if (input != input)
      gradient = params->nan_propagation ? input : 0.0f;
    else
      gradient = input > 0.0f ? dy[dy_offset] : 0.0f;

    const float old_gradient = params->beta == 0.0f ? 0.0f
                                                    : params->beta * dst[dst_offset];
    result = params->alpha * gradient + old_gradient;
  }

  dst[dst_offset] = result;
}
