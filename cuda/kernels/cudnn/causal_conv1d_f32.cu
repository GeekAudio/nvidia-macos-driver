#include "causal_conv1d_f32_abi.h"

#include <stdint.h>

#define NVK_CAUSAL_DEVICE_INLINE \
  static __attribute__((device, always_inline)) inline

NVK_CAUSAL_DEVICE_INLINE float nvk_causal_exp(float value) {
  float result;
  asm("ex2.approx.f32 %0, %1;"
      : "=f"(result)
      : "f"(value * 1.4426950408889634f));
  return result;
}

NVK_CAUSAL_DEVICE_INLINE float nvk_causal_sigmoid(float value) {
  if (value >= 0.0f) {
    const float exponent = nvk_causal_exp(-value);
    return 1.0f / (1.0f + exponent);
  }
  const float exponent = nvk_causal_exp(value);
  return exponent / (1.0f + exponent);
}

NVK_CAUSAL_DEVICE_INLINE float nvk_causal_pre_activation(
    const nvk_cudnn_causal_conv1d_params *params, const float *x,
    const float *weight, const float *bias, uint32_t n, uint32_t c,
    uint32_t t) {
  const uint64_t input_base =
      ((uint64_t)n * params->dim + c) * params->seq_len;
  const uint64_t filter_base = (uint64_t)c * params->kernel_size;
  float value = bias[c];
  for (uint32_t tap = 0; tap < params->kernel_size; ++tap) {
    const uint32_t lag = params->kernel_size - 1u - tap;
    if (t >= lag)
      value += x[input_base + t - lag] * weight[filter_base + tap];
  }
  return value;
}

NVK_CAUSAL_DEVICE_INLINE float nvk_causal_activation(
    const nvk_cudnn_causal_conv1d_params *params, float value) {
  if (params->activation == 0u)
    return value;
  return value * nvk_causal_sigmoid(value);
}

NVK_CAUSAL_DEVICE_INLINE float nvk_causal_activation_gradient(
    const nvk_cudnn_causal_conv1d_params *params, float value, float dy) {
  if (params->activation == 0u)
    return dy;
  const float sigmoid = nvk_causal_sigmoid(value);
  return dy * sigmoid * (1.0f + value * (1.0f - sigmoid));
}

extern "C" __global__ void nvk_cudnn_causal_conv1d_forward_f32_v1(
    const nvk_cudnn_causal_conv1d_params params) {
  const uint64_t count =
      (uint64_t)params.batch * params.dim * params.seq_len;
  const uint64_t first = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t step = (uint64_t)gridDim.x * blockDim.x;
  const float *x = (const float *)(uintptr_t)params.x;
  const float *weight = (const float *)(uintptr_t)params.weight;
  const float *bias = (const float *)(uintptr_t)params.bias;
  float *y = (float *)(uintptr_t)params.y;
  const uint64_t channel_plane = (uint64_t)params.dim * params.seq_len;
  const uint64_t channel_size = params.seq_len;
  for (uint64_t index = first; index < count; index += step) {
    const uint32_t n = (uint32_t)(index / channel_plane);
    const uint64_t batch_offset = index % channel_plane;
    const uint32_t c = (uint32_t)(batch_offset / channel_size);
    const uint32_t t = (uint32_t)(batch_offset % channel_size);
    const float pre_activation =
        nvk_causal_pre_activation(&params, x, weight, bias, n, c, t);
    y[index] = nvk_causal_activation(&params, pre_activation);
  }
}

extern "C" __global__ void nvk_cudnn_causal_conv1d_backward_dx_f32_v1(
    const nvk_cudnn_causal_conv1d_params params) {
  const uint64_t count =
      (uint64_t)params.batch * params.dim * params.seq_len;
  const uint64_t first = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t step = (uint64_t)gridDim.x * blockDim.x;
  const float *x = (const float *)(uintptr_t)params.x;
  const float *weight = (const float *)(uintptr_t)params.weight;
  const float *bias = (const float *)(uintptr_t)params.bias;
  const float *dy = (const float *)(uintptr_t)params.dy;
  float *dx = (float *)(uintptr_t)params.dx;
  const uint64_t channel_plane = (uint64_t)params.dim * params.seq_len;
  for (uint64_t index = first; index < count; index += step) {
    const uint32_t n = (uint32_t)(index / channel_plane);
    const uint64_t batch_offset = index % channel_plane;
    const uint32_t c = (uint32_t)(batch_offset / params.seq_len);
    const uint32_t t = (uint32_t)(batch_offset % params.seq_len);
    const uint64_t filter_base = (uint64_t)c * params.kernel_size;
    float sum = 0.0f;
    const uint32_t last_output =
        params.seq_len - 1u - t < params.kernel_size - 1u
            ? params.seq_len - 1u
            : t + params.kernel_size - 1u;
    for (uint32_t output_t = t; output_t <= last_output; ++output_t) {
      const uint32_t lag = output_t - t;
      const float pre_activation =
          nvk_causal_pre_activation(&params, x, weight, bias, n, c, output_t);
      const float output_gradient = nvk_causal_activation_gradient(
          &params, pre_activation, dy[(uint64_t)n * channel_plane +
                                      (uint64_t)c * params.seq_len + output_t]);
      sum += output_gradient * weight[filter_base + params.kernel_size - 1u - lag];
    }
    dx[index] = sum;
  }
}

extern "C" __global__ void nvk_cudnn_causal_conv1d_backward_dweight_f32_v1(
    const nvk_cudnn_causal_conv1d_params params) {
  const uint64_t count = (uint64_t)params.dim * params.kernel_size;
  const uint64_t first = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t step = (uint64_t)gridDim.x * blockDim.x;
  const float *x = (const float *)(uintptr_t)params.x;
  const float *weight = (const float *)(uintptr_t)params.weight;
  const float *bias = (const float *)(uintptr_t)params.bias;
  const float *dy = (const float *)(uintptr_t)params.dy;
  float *dweight = (float *)(uintptr_t)params.dweight;
  const uint64_t channel_plane = (uint64_t)params.dim * params.seq_len;
  for (uint64_t index = first; index < count; index += step) {
    const uint32_t c = (uint32_t)(index / params.kernel_size);
    const uint32_t tap = (uint32_t)(index % params.kernel_size);
    const uint32_t lag = params.kernel_size - 1u - tap;
    float sum = 0.0f;
    for (uint32_t n = 0; n < params.batch; ++n)
      for (uint32_t t = lag; t < params.seq_len; ++t) {
        const float pre_activation =
            nvk_causal_pre_activation(&params, x, weight, bias, n, c, t);
        const float output_gradient = nvk_causal_activation_gradient(
            &params, pre_activation,
            dy[(uint64_t)n * channel_plane +
               (uint64_t)c * params.seq_len + t]);
        const uint64_t input_index =
            ((uint64_t)n * params.dim + c) * params.seq_len + t - lag;
        sum += output_gradient * x[input_index];
      }
    dweight[index] += sum;
  }
}

extern "C" __global__ void nvk_cudnn_causal_conv1d_backward_dbias_f32_v1(
    const nvk_cudnn_causal_conv1d_params params) {
  const uint64_t first = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t step = (uint64_t)gridDim.x * blockDim.x;
  const float *x = (const float *)(uintptr_t)params.x;
  const float *weight = (const float *)(uintptr_t)params.weight;
  const float *bias = (const float *)(uintptr_t)params.bias;
  const float *dy = (const float *)(uintptr_t)params.dy;
  float *dbias = (float *)(uintptr_t)params.dbias;
  const uint64_t channel_plane = (uint64_t)params.dim * params.seq_len;
  for (uint64_t c = first; c < params.dim; c += step) {
    float sum = 0.0f;
    for (uint32_t n = 0; n < params.batch; ++n)
      for (uint32_t t = 0; t < params.seq_len; ++t) {
        const float pre_activation = nvk_causal_pre_activation(
            &params, x, weight, bias, n, (uint32_t)c, t);
        const uint64_t index = (uint64_t)n * channel_plane +
                               c * params.seq_len + t;
        sum += nvk_causal_activation_gradient(&params, pre_activation,
                                              dy[index]);
      }
    dbias[c] += sum;
  }
}
