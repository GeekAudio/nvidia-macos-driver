#include "activation_f32_abi.h"
#include "activation_rank5_abi.h"
#include "../cublaslt/gemm_device_helpers.h"

#include <stdint.h>

#define DEVICE_INLINE static __attribute__((device, always_inline)) inline

DEVICE_INLINE float activation_exp(float x) {
  float result;
  asm("ex2.approx.f32 %0, %1;" : "=f"(result) : "f"(x * 1.4426950408889634f));
  return result;
}

DEVICE_INLINE float activation_tanh(float x) {
  const float magnitude = __builtin_fabsf(x);
  if (magnitude < 0.125f) {
    const float t = x * x;
    return x + (x * t) * (-1.0f / 3.0f + t * (2.0f / 15.0f - t * (17.0f / 315.0f)));
  }
  const float e = activation_exp(-2.0f * magnitude);
  return __builtin_copysignf((1.0f - e) / (1.0f + e), x);
}

DEVICE_INLINE float sigmoid(float x) {
  const float e = activation_exp(-__builtin_fabsf(x));
  return (x < 0.0f ? e : 1.0f) / (1.0f + e);
}

template <typename Params>
DEVICE_INLINE float activate(const Params *p, float x) {
  switch (p->mode) {
  case NVK_ACT_SIGMOID:
    return sigmoid(x);
  case NVK_ACT_TANH:
    return activation_tanh(x);
  case NVK_ACT_ELU: {
    if (x >= 0.0f)
      return x;
    // Avoid subtracting two near-equal FP32 values around zero.
    if (x > -0.125f) {
      const float tail = 1.0f / 6 + x * (1.0f / 24 + x * (1.0f / 120 + x / 720));
      return p->parameter * (x + x * x * (0.5f + x * tail));
    }
    return p->parameter * (activation_exp(x) - 1.0f);
  }
  case NVK_ACT_SWISH: {
    if (p->parameter == 0.0f)
      return 0.5f * x;
    const float z = p->parameter * x;
    if (z == -__builtin_inff())
      return __builtin_copysignf(0.0f, x);
    return x * sigmoid(z);
  }
  default: // ReLU and clipped ReLU
    if (x != x)
      return p->nan_propagation ? x : 0.0f;
    if (x <= 0.0f)
      return 0.0f;
    return p->mode == NVK_ACT_CLIPPED_RELU && x > p->parameter ? p->parameter : x;
  }
}

template <typename Params>
DEVICE_INLINE float backward(const Params *p, float x, float dy,
                             uint64_t y_offset) {
  switch (p->mode) {
  case NVK_ACT_SIGMOID: {
    const float v = nvk_gemm_load(p->y, y_offset, p->storage_type);
    return (v * (1.0f - v)) * dy;
  }
  case NVK_ACT_TANH: {
    const float v = nvk_gemm_load(p->y, y_offset, p->storage_type);
    return ((1.0f - v) * (1.0f + v)) * dy;
  }
  case NVK_ACT_ELU:
    return x >= 0.0f ? dy : (p->parameter * activation_exp(x)) * dy;
  case NVK_ACT_SWISH: {
    if (p->parameter == 0.0f)
      return 0.5f * dy;
    const float z = p->parameter * x;
    if (__builtin_isinf(z))
      return z > 0.0f ? dy : 0.0f;
    const float e = activation_exp(-__builtin_fabsf(z));
    const float inv = 1.0f / (1.0f + e);
    const float v = z < 0.0f ? e * inv : inv;
    return (v + z * (e * inv * inv)) * dy;
  }
  default:
    if (x != x)
      return p->nan_propagation ? x : 0.0f;
    return x > 0.0f && (p->mode != NVK_ACT_CLIPPED_RELU || x < p->parameter) ? dy : 0.0f;
  }
}

extern "C" __global__ void
nvk_cudnn_activation_v3(nvk_cudnn_activation_params args) {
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
  const uint32_t storage_type = params->storage_type;
  float result;

  if (params->direction == NVK_CUDNN_ACTIVATION_FORWARD) {
    const float input = nvk_gemm_load(params->x, x_offset, storage_type);
    const float activated = activate(params, input);
    const float old_output = params->beta == 0.0f ? 0.0f
        : params->beta * nvk_gemm_load(params->dst, dst_offset, storage_type);
    result = params->alpha * activated + old_output;
    nvk_gemm_store(params->dst, dst_offset, storage_type, result);
  } else {
    const uint64_t dy_offset = (uint64_t)n * params->dy_strides[0] +
                               (uint64_t)c * params->dy_strides[1] +
                               (uint64_t)h * params->dy_strides[2] +
                               (uint64_t)w * params->dy_strides[3];
    const float input = nvk_gemm_load(params->x, x_offset, storage_type);
    const uint64_t y_offset = (uint64_t)n * params->y_strides[0] +
                              (uint64_t)c * params->y_strides[1] +
                              (uint64_t)h * params->y_strides[2] +
                              (uint64_t)w * params->y_strides[3];
    const float gradient = backward(
        params, input, nvk_gemm_load(params->dy, dy_offset, storage_type),
        y_offset);
    const float old_gradient = params->beta == 0.0f ? 0.0f
        : params->beta * nvk_gemm_load(params->dst, dst_offset, storage_type);
    result = params->alpha * gradient + old_gradient;
    nvk_gemm_store(params->dst, dst_offset, storage_type, result);
  }
}

DEVICE_INLINE uint64_t activation_rank5_offset(const uint32_t stride[5],
                                               uint64_t n, uint64_t c,
                                               uint64_t d, uint64_t h,
                                               uint64_t w) {
  return n * stride[0] + c * stride[1] + d * stride[2] +
         h * stride[3] + w * stride[4];
}

extern "C" __global__ void
nvk_cudnn_activation_v4(nvk_cudnn_activation_rank5_params args) {
  const nvk_cudnn_activation_rank5_params *params = &args;
  const uint64_t count = (uint64_t)params->dimensions[0] *
                         params->dimensions[1] * params->dimensions[2] *
                         params->dimensions[3] * params->dimensions[4];
  const uint64_t index = (uint64_t)blockIdx.x * (uint64_t)blockDim.x +
                         (uint64_t)threadIdx.x;
  if (index >= count)
    return;

  const uint32_t width = params->dimensions[4];
  uint64_t remaining = index;
  const uint32_t w = (uint32_t)(remaining % width);
  remaining /= width;
  const uint32_t height = params->dimensions[3];
  const uint32_t h = (uint32_t)(remaining % height);
  remaining /= height;
  const uint32_t depth = params->dimensions[2];
  const uint32_t d = (uint32_t)(remaining % depth);
  remaining /= depth;
  const uint32_t channels = params->dimensions[1];
  const uint32_t c = (uint32_t)(remaining % channels);
  const uint32_t n = (uint32_t)(remaining / channels);

  const uint64_t x_offset = activation_rank5_offset(
      params->x_strides, n, c, d, h, w);
  const uint64_t dst_offset = activation_rank5_offset(
      params->dst_strides, n, c, d, h, w);
  const uint32_t storage_type = params->storage_type;
  float result;

  if (params->direction == NVK_CUDNN_ACTIVATION_FORWARD) {
    const float input = nvk_gemm_load(params->x, x_offset, storage_type);
    const float activated = activate(params, input);
    const float old_output = params->beta == 0.0f
        ? 0.0f : params->beta * nvk_gemm_load(params->dst, dst_offset,
                                               storage_type);
    result = params->alpha * activated + old_output;
  } else {
    const uint64_t dy_offset = activation_rank5_offset(
        params->dy_strides, n, c, d, h, w);
    const float input = nvk_gemm_load(params->x, x_offset, storage_type);
    const uint64_t y_offset = activation_rank5_offset(
        params->y_strides, n, c, d, h, w);
    const float gradient = backward(
        params, input, nvk_gemm_load(params->dy, dy_offset, storage_type),
        y_offset);
    const float old_gradient = params->beta == 0.0f
        ? 0.0f : params->beta * nvk_gemm_load(params->dst, dst_offset,
                                               storage_type);
    result = params->alpha * gradient + old_gradient;
  }
  nvk_gemm_store(params->dst, dst_offset, storage_type, result);
}
