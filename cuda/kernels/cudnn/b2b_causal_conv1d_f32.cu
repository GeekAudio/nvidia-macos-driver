#include "b2b_causal_conv1d_f32_abi.h"

#include <stdint.h>

static __attribute__((device, always_inline)) inline uint64_t
nvk_b2b_causal_input_index(const nvk_cudnn_b2b_causal_conv1d_params *params,
                           uint32_t n, uint32_t d, uint32_t projection,
                           uint32_t t) {
  return ((((uint64_t)n * params->dim + d) * 3u + projection) *
          params->seq_len) +
         t;
}

static __attribute__((device, always_inline)) inline uint64_t
nvk_b2b_causal_proj_weight_index(
    const nvk_cudnn_b2b_causal_conv1d_params *params, uint32_t d,
    uint32_t projection, uint32_t tap) {
  return (((uint64_t)d * 3u + projection) * params->kernel_size_proj) + tap;
}

static __attribute__((device, always_inline)) inline uint64_t
nvk_b2b_causal_output_index(const nvk_cudnn_b2b_causal_conv1d_params *params,
                            uint32_t n, uint32_t d, uint32_t t) {
  return ((uint64_t)n * params->dim + d) * params->seq_len + t;
}

static __attribute__((device, always_inline)) inline float
nvk_b2b_causal_projection(
    const nvk_cudnn_b2b_causal_conv1d_params *params, const float *x,
    const float *weights_proj, uint32_t n, uint32_t d, uint32_t projection,
    uint32_t t) {
  float value = 0.0f;
  for (uint32_t tap = 0; tap < params->kernel_size_proj; ++tap) {
    const uint32_t lag = params->kernel_size_proj - 1u - tap;
    if (t >= lag)
      value +=
          x[nvk_b2b_causal_input_index(params, n, d, projection, t - lag)] *
          weights_proj[nvk_b2b_causal_proj_weight_index(
              params, d, projection, tap)];
  }
  return value;
}

static __attribute__((device, always_inline)) inline float nvk_b2b_causal_gate(
    const nvk_cudnn_b2b_causal_conv1d_params *params, const float *x,
    const float *weights_proj, uint32_t n, uint32_t d, uint32_t t) {
  const float proj1 = nvk_b2b_causal_projection(params, x, weights_proj, n, d,
                                                1u, t);
  const float proj2 = nvk_b2b_causal_projection(params, x, weights_proj, n, d,
                                                2u, t);
  return proj1 * proj2;
}

extern "C" __global__ void nvk_cudnn_b2b_causal_conv1d_forward_f32_v1(
    const nvk_cudnn_b2b_causal_conv1d_params params) {
  const uint64_t count =
      (uint64_t)params.batch * params.dim * params.seq_len;
  const uint64_t first = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t step = (uint64_t)gridDim.x * blockDim.x;
  const float *x = (const float *)(uintptr_t)params.x;
  const float *weights_proj = (const float *)(uintptr_t)params.weights_proj;
  const float *weights_mixer = (const float *)(uintptr_t)params.weights_mixer;
  const float *skip_bias = (const float *)(uintptr_t)params.skip_bias;
  float *y = (float *)(uintptr_t)params.y;
  float *y_gated = (float *)(uintptr_t)params.y_gated;

  for (uint64_t index = first; index < count; index += step) {
    const uint32_t t = (uint32_t)(index % params.seq_len);
    const uint64_t batch_channel = index / params.seq_len;
    const uint32_t d = (uint32_t)(batch_channel % params.dim);
    const uint32_t n = (uint32_t)(batch_channel / params.dim);
    const float proj0 =
        nvk_b2b_causal_projection(&params, x, weights_proj, n, d, 0u, t);
    float mixer = 0.0f;
    for (uint32_t tap = 0; tap < params.kernel_size_mixer; ++tap) {
      const uint32_t lag = params.kernel_size_mixer - 1u - tap;
      if (t >= lag)
        mixer += nvk_b2b_causal_gate(&params, x, weights_proj, n, d, t - lag) *
                 weights_mixer[(uint64_t)d * params.kernel_size_mixer + tap];
    }
    const float gate =
        nvk_b2b_causal_gate(&params, x, weights_proj, n, d, t);
    const uint64_t out_index =
        nvk_b2b_causal_output_index(&params, n, d, t);
    const float intermediate = mixer + skip_bias[d] * gate;
    y[out_index] = intermediate;
    y_gated[out_index] = intermediate * proj0;
  }
}
