#include "lrn_f32_abi.h"

#define LRN_DEVICE static __attribute__((device, always_inline)) inline

LRN_DEVICE float lrn_pow_scale(float scale, float exponent) {
  float log2_scale;
  float result;
  asm volatile("lg2.approx.f32 %0, %1;"
               : "=f"(log2_scale) : "f"(scale));
  asm volatile("ex2.approx.f32 %0, %1;"
               : "=f"(result) : "f"(exponent * log2_scale));
  return result;
}

LRN_DEVICE uint64_t lrn_offset(uint32_t n, uint32_t c, uint32_t h, uint32_t w,
                               const uint32_t strides[4]) {
  return (uint64_t)n * strides[0] + (uint64_t)c * strides[1] +
         (uint64_t)h * strides[2] + (uint64_t)w * strides[3];
}

LRN_DEVICE uint64_t lrn_count(const nvk_cudnn_lrn_params *p) {
  return (uint64_t)p->dimensions[0] * p->dimensions[1] *
         p->dimensions[2] * p->dimensions[3];
}

LRN_DEVICE void lrn_coordinates(const nvk_cudnn_lrn_params *p, uint64_t index,
                                uint32_t *n, uint32_t *c, uint32_t *h,
                                uint32_t *w) {
  *w = (uint32_t)(index % p->dimensions[3]);
  index /= p->dimensions[3];
  *h = (uint32_t)(index % p->dimensions[2]);
  index /= p->dimensions[2];
  *c = (uint32_t)(index % p->dimensions[1]);
  *n = (uint32_t)(index / p->dimensions[1]);
}

LRN_DEVICE float lrn_scale(const nvk_cudnn_lrn_params *p, uint32_t n,
                           uint32_t c, uint32_t h, uint32_t w) {
  const uint32_t channels = p->dimensions[1];
  const uint32_t left = (p->window - 1u) / 2u;
  const uint32_t right = p->window - left - 1u;
  const uint32_t first = c > left ? c - left : 0u;
  const uint32_t last = c + right < channels ? c + right : channels - 1u;
  const float *x = (const float *)(uintptr_t)p->x;
  float sum = 0.0f;
  for (uint32_t channel = first; channel <= last; ++channel) {
    const float value = x[lrn_offset(n, channel, h, w, p->x_strides)];
    sum += value * value;
  }
  return p->lrn_k + (p->lrn_alpha / (float)p->window) * sum;
}

extern "C" __global__ void
nvk_cudnn_lrn_f32(nvk_cudnn_lrn_params p) {
  const uint64_t index = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t count = lrn_count(&p);
  if (index >= count || p.window == 0 || p.direction > NVK_CUDNN_LRN_BACKWARD)
    return;

  uint32_t n, c, h, w;
  lrn_coordinates(&p, index, &n, &c, &h, &w);
  const uint32_t channels = p.dimensions[1];
  const uint32_t left = (p.window - 1u) / 2u;
  const uint32_t right = p.window - left - 1u;
  const uint64_t x_offset = lrn_offset(n, c, h, w, p.x_strides);
  const float *x = (const float *)(uintptr_t)p.x;
  const float input = x[x_offset];

  if (p.direction == NVK_CUDNN_LRN_FORWARD) {
    const float *y = (const float *)(uintptr_t)p.y;
    const uint64_t y_offset = lrn_offset(n, c, h, w, p.y_strides);
    const float scale = lrn_scale(&p, n, c, h, w);
    const float normalized = input * lrn_pow_scale(scale, -p.lrn_beta);
    const float old_output = p.beta == 0.0f ? 0.0f : p.beta * y[y_offset];
    ((float *)(uintptr_t)p.y)[y_offset] = p.alpha * normalized + old_output;
    return;
  }

  const float *dy = (const float *)(uintptr_t)p.dy;
  float *dx = (float *)(uintptr_t)p.dx;
  const uint64_t dy_offset = lrn_offset(n, c, h, w, p.dy_strides);
  const uint64_t dx_offset = lrn_offset(n, c, h, w, p.dx_strides);
  const uint32_t first_output = c > right ? c - right : 0u;
  const uint32_t last_output = c + left < channels ? c + left : channels - 1u;
  float cross_sum = 0.0f;
  for (uint32_t out_channel = first_output; out_channel <= last_output;
       ++out_channel) {
    const float output_scale = lrn_scale(&p, n, out_channel, h, w);
    const float output_value =
        x[lrn_offset(n, out_channel, h, w, p.x_strides)];
    const float output_gradient =
        dy[lrn_offset(n, out_channel, h, w, p.dy_strides)];
    cross_sum += output_gradient * output_value *
                 lrn_pow_scale(output_scale, -p.lrn_beta - 1.0f);
  }
  const float scale = lrn_scale(&p, n, c, h, w);
  const float local = dy[dy_offset] * lrn_pow_scale(scale, -p.lrn_beta);
  const float derivative =
      local - ((2.0f * p.lrn_alpha * p.lrn_beta) / (float)p.window) *
                  input * cross_sum;
  const float old_gradient = p.beta == 0.0f ? 0.0f : p.beta * dx[dx_offset];
  dx[dx_offset] = p.alpha * derivative + old_gradient;
}
