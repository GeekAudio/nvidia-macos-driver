#include "causal_conv1d_f32_abi.h"

#include <stdint.h>

#define NVK_CAUSAL_NWH_DEVICE_INLINE \
  static __attribute__((device, always_inline)) inline

NVK_CAUSAL_NWH_DEVICE_INLINE float nvk_causal_nwh_exp(float value) {
  float result;
  asm("ex2.approx.f32 %0, %1;"
      : "=f"(result)
      : "f"(value * 1.4426950408889634f));
  return result;
}

NVK_CAUSAL_NWH_DEVICE_INLINE float nvk_causal_nwh_sigmoid(float value) {
  if (value >= 0.0f) {
    const float exponent = nvk_causal_nwh_exp(-value);
    return 1.0f / (1.0f + exponent);
  }
  const float exponent = nvk_causal_nwh_exp(value);
  return exponent / (1.0f + exponent);
}

NVK_CAUSAL_NWH_DEVICE_INLINE uint64_t nvk_causal_nwh_index(
    const nvk_cudnn_causal_conv1d_params *params, uint32_t n, uint32_t t,
    uint32_t c) {
  return ((uint64_t)n * params->seq_len + t) * params->dim + c;
}

NVK_CAUSAL_NWH_DEVICE_INLINE float nvk_causal_nwh_pre_activation(
    const nvk_cudnn_causal_conv1d_params *params, const float *x,
    const float *weight, const float *bias, uint32_t n, uint32_t t,
    uint32_t c) {
  float value = bias[c];
  for (uint32_t tap = 0; tap < params->kernel_size; ++tap) {
    const uint32_t lag = params->kernel_size - 1u - tap;
    if (t >= lag)
      value += x[nvk_causal_nwh_index(params, n, t - lag, c)] *
               weight[(uint64_t)tap * params->dim + c];
  }
  return value;
}

NVK_CAUSAL_NWH_DEVICE_INLINE float nvk_causal_nwh_activation(
    const nvk_cudnn_causal_conv1d_params *params, float value) {
  if (params->activation == 0u)
    return value;
  return value * nvk_causal_nwh_sigmoid(value);
}

NVK_CAUSAL_NWH_DEVICE_INLINE float nvk_causal_nwh_activation_gradient(
    const nvk_cudnn_causal_conv1d_params *params, float value, float dy) {
  if (params->activation == 0u)
    return dy;
  const float sigmoid = nvk_causal_nwh_sigmoid(value);
  return dy * sigmoid * (1.0f + value * (1.0f - sigmoid));
}

extern "C" __global__ void nvk_cudnn_causal_conv1d_nwh_forward_f32_v1(
    const nvk_cudnn_causal_conv1d_params params) {
  const uint64_t count =
      (uint64_t)params.batch * params.seq_len * params.dim;
  const uint64_t first = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t step = (uint64_t)gridDim.x * blockDim.x;
  const float *x = (const float *)(uintptr_t)params.x;
  const float *weight = (const float *)(uintptr_t)params.weight;
  const float *bias = (const float *)(uintptr_t)params.bias;
  float *y = (float *)(uintptr_t)params.y;
  for (uint64_t index = first; index < count; index += step) {
    const uint32_t c = (uint32_t)(index % params.dim);
    const uint64_t batch_time = index / params.dim;
    const uint32_t t = (uint32_t)(batch_time % params.seq_len);
    const uint32_t n = (uint32_t)(batch_time / params.seq_len);
    const float pre_activation =
        nvk_causal_nwh_pre_activation(&params, x, weight, bias, n, t, c);
    y[index] = nvk_causal_nwh_activation(&params, pre_activation);
  }
}

extern "C" __global__ void nvk_cudnn_causal_conv1d_nwh_backward_dx_f32_v1(
    const nvk_cudnn_causal_conv1d_params params) {
  const uint64_t count =
      (uint64_t)params.batch * params.seq_len * params.dim;
  const uint64_t first = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t step = (uint64_t)gridDim.x * blockDim.x;
  const float *x = (const float *)(uintptr_t)params.x;
  const float *weight = (const float *)(uintptr_t)params.weight;
  const float *bias = (const float *)(uintptr_t)params.bias;
  const float *dy = (const float *)(uintptr_t)params.dy;
  float *dx = (float *)(uintptr_t)params.dx;
  for (uint64_t index = first; index < count; index += step) {
    const uint32_t c = (uint32_t)(index % params.dim);
    const uint64_t batch_time = index / params.dim;
    const uint32_t t = (uint32_t)(batch_time % params.seq_len);
    const uint32_t n = (uint32_t)(batch_time / params.seq_len);
    float sum = 0.0f;
    const uint32_t last_output =
        params.seq_len - 1u - t < params.kernel_size - 1u
            ? params.seq_len - 1u
            : t + params.kernel_size - 1u;
    for (uint32_t output_t = t; output_t <= last_output; ++output_t) {
      const uint32_t lag = output_t - t;
      const float pre_activation = nvk_causal_nwh_pre_activation(
          &params, x, weight, bias, n, output_t, c);
      const float output_gradient = nvk_causal_nwh_activation_gradient(
          &params, pre_activation,
          dy[nvk_causal_nwh_index(&params, n, output_t, c)]);
      sum += output_gradient *
             weight[(uint64_t)(params.kernel_size - 1u - lag) * params.dim +
                    c];
    }
    dx[index] = sum;
  }
}

extern "C" __global__ void
nvk_cudnn_causal_conv1d_nwh_backward_dweight_f32_v1(
    const nvk_cudnn_causal_conv1d_params params) {
  const uint64_t count = (uint64_t)params.kernel_size * params.dim;
  const uint64_t first = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t step = (uint64_t)gridDim.x * blockDim.x;
  const float *x = (const float *)(uintptr_t)params.x;
  const float *weight = (const float *)(uintptr_t)params.weight;
  const float *bias = (const float *)(uintptr_t)params.bias;
  const float *dy = (const float *)(uintptr_t)params.dy;
  float *dweight = (float *)(uintptr_t)params.dweight;
  for (uint64_t index = first; index < count; index += step) {
    const uint32_t c = (uint32_t)(index % params.dim);
    const uint32_t tap = (uint32_t)(index / params.dim);
    const uint32_t lag = params.kernel_size - 1u - tap;
    float sum = 0.0f;
    for (uint32_t n = 0; n < params.batch; ++n)
      for (uint32_t t = lag; t < params.seq_len; ++t) {
        const float pre_activation =
            nvk_causal_nwh_pre_activation(&params, x, weight, bias, n, t, c);
        const float output_gradient = nvk_causal_nwh_activation_gradient(
            &params, pre_activation,
            dy[nvk_causal_nwh_index(&params, n, t, c)]);
        sum += output_gradient *
               x[nvk_causal_nwh_index(&params, n, t - lag, c)];
      }
    dweight[index] += sum;
  }
}

extern "C" __global__ void
nvk_cudnn_causal_conv1d_nwh_backward_dbias_f32_v1(
    const nvk_cudnn_causal_conv1d_params params) {
  const uint64_t first = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t step = (uint64_t)gridDim.x * blockDim.x;
  const float *x = (const float *)(uintptr_t)params.x;
  const float *weight = (const float *)(uintptr_t)params.weight;
  const float *bias = (const float *)(uintptr_t)params.bias;
  const float *dy = (const float *)(uintptr_t)params.dy;
  float *dbias = (float *)(uintptr_t)params.dbias;
  for (uint64_t c = first; c < params.dim; c += step) {
    float sum = 0.0f;
    for (uint32_t n = 0; n < params.batch; ++n)
      for (uint32_t t = 0; t < params.seq_len; ++t) {
        const float pre_activation = nvk_causal_nwh_pre_activation(
            &params, x, weight, bias, n, t, (uint32_t)c);
        sum += nvk_causal_nwh_activation_gradient(
            &params, pre_activation,
            dy[nvk_causal_nwh_index(&params, n, t, (uint32_t)c)]);
      }
    dbias[c] += sum;
  }
}
