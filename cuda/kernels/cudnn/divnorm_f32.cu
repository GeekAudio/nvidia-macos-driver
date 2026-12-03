#include "divnorm_f32_abi.h"

#define DIVNORM_DEVICE static __attribute__((device, always_inline)) inline

enum {
  DIVNORM_PHASE_RESIDUAL = 0,
  DIVNORM_PHASE_VARIANCE = 1,
  DIVNORM_PHASE_FORWARD = 2,
  DIVNORM_PHASE_BACKWARD = 3
};

DIVNORM_DEVICE uint64_t divnorm_count(const nvk_cudnn_divnorm_params *p) {
  return (uint64_t)p->dimensions[0] * p->dimensions[1] *
         p->dimensions[2] * p->dimensions[3] * p->dimensions[4];
}

DIVNORM_DEVICE void divnorm_coordinates(const nvk_cudnn_divnorm_params *p,
                                        uint64_t index, uint32_t *n,
                                        uint32_t *c, uint32_t *d,
                                        uint32_t *h, uint32_t *w) {
  *w = (uint32_t)(index % p->dimensions[4]);
  index /= p->dimensions[4];
  *h = (uint32_t)(index % p->dimensions[3]);
  index /= p->dimensions[3];
  *d = (uint32_t)(index % p->dimensions[2]);
  index /= p->dimensions[2];
  *c = (uint32_t)(index % p->dimensions[1]);
  *n = (uint32_t)(index / p->dimensions[1]);
}

DIVNORM_DEVICE uint64_t divnorm_offset(uint32_t n, uint32_t c, uint32_t d,
                                       uint32_t h, uint32_t w,
                                       const uint32_t strides[5]) {
  return (uint64_t)n * strides[0] + (uint64_t)c * strides[1] +
         (uint64_t)d * strides[2] + (uint64_t)h * strides[3] +
         (uint64_t)w * strides[4];
}

DIVNORM_DEVICE float divnorm_power(float value, float exponent) {
  if (exponent == 0.0f)
    return 1.0f;
  if (value == 0.0f && exponent > 0.0f)
    return 0.0f;
  float log2_value;
  float result;
  asm volatile("lg2.approx.f32 %0, %1;"
               : "=f"(log2_value) : "f"(value));
  asm volatile("ex2.approx.f32 %0, %1;"
               : "=f"(result) : "f"(exponent * log2_value));
  return result;
}

DIVNORM_DEVICE void divnorm_residual(const nvk_cudnn_divnorm_params *p,
                                     uint64_t index) {
  uint32_t n, c, d, h, w;
  divnorm_coordinates(p, index, &n, &c, &d, &h, &w);
  const uint64_t x_offset = divnorm_offset(n, c, d, h, w, p->x_strides);
  const float x_value = ((const float *)(uintptr_t)p->x)[x_offset];
  /* Snapshot raw X before Y can alias X in the final forward pass. */
  ((float *)(uintptr_t)p->temp)[x_offset] = x_value;
}

DIVNORM_DEVICE uint32_t divnorm_lower_bound(uint32_t coordinate,
                                            uint32_t extent,
                                            uint32_t radius) {
  (void)extent;
  return coordinate > radius ? coordinate - radius : 0u;
}

DIVNORM_DEVICE uint32_t divnorm_upper_bound(uint32_t coordinate,
                                            uint32_t extent,
                                            uint32_t radius) {
  const uint64_t bound = (uint64_t)coordinate + radius;
  return bound < extent ? (uint32_t)bound : extent - 1u;
}

DIVNORM_DEVICE float divnorm_variance(const nvk_cudnn_divnorm_params *p,
                                      uint32_t n, uint32_t c, uint32_t d,
                                      uint32_t h, uint32_t w) {
  const uint32_t left = (p->window - 1u) / 2u;
  const uint32_t right = p->window - left - 1u;
  const uint32_t first_d = p->spatial_rank == 3
                               ? divnorm_lower_bound(d, p->dimensions[2], left)
                               : d;
  const uint32_t last_d = p->spatial_rank == 3
                              ? divnorm_upper_bound(d, p->dimensions[2], right)
                              : d;
  const uint32_t first_h = divnorm_lower_bound(h, p->dimensions[3], left);
  const uint32_t last_h = divnorm_upper_bound(h, p->dimensions[3], right);
  const uint32_t first_w = divnorm_lower_bound(w, p->dimensions[4], left);
  const uint32_t last_w = divnorm_upper_bound(w, p->dimensions[4], right);
  const float *input = (const float *)(uintptr_t)p->temp;
  const float center_mean = p->means == 0
      ? 0.0f
      : ((const float *)(uintptr_t)p->means)[divnorm_offset(
            n, c, d, h, w, p->x_strides)];
  float sum = 0.0f;
  for (uint32_t z = first_d; z <= last_d; ++z)
    for (uint32_t y = first_h; y <= last_h; ++y)
      for (uint32_t x = first_w; x <= last_w; ++x) {
        const float value = input[divnorm_offset(
            n, c, z, y, x, p->x_strides)] - center_mean;
        sum += value * value;
      }
  return p->lrn_k + p->variance_scale * sum;
}

DIVNORM_DEVICE void divnorm_variance_write(
    const nvk_cudnn_divnorm_params *p, uint64_t index) {
  uint32_t n, c, d, h, w;
  divnorm_coordinates(p, index, &n, &c, &d, &h, &w);
  const uint64_t offset = divnorm_offset(n, c, d, h, w, p->x_strides);
  ((float *)(uintptr_t)p->temp2)[offset] =
      divnorm_variance(p, n, c, d, h, w);
}

extern "C" __global__ void
nvk_cudnn_divnorm_residual_f32_v1(nvk_cudnn_divnorm_params p) {
  const uint64_t index = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (index < divnorm_count(&p))
    divnorm_residual(&p, index);
}

extern "C" __global__ void
nvk_cudnn_divnorm_variance_f32_v1(nvk_cudnn_divnorm_params p) {
  const uint64_t index = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (index < divnorm_count(&p))
    divnorm_variance_write(&p, index);
}

extern "C" __global__ void
nvk_cudnn_divnorm_forward_f32_v1(nvk_cudnn_divnorm_params p) {
  const uint64_t index = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= divnorm_count(&p))
    return;
  uint32_t n, c, d, h, w;
  divnorm_coordinates(&p, index, &n, &c, &d, &h, &w);
  const uint64_t x_offset = divnorm_offset(n, c, d, h, w, p.x_strides);
  const uint64_t y_offset = divnorm_offset(n, c, d, h, w, p.y_strides);
  const float input = ((const float *)(uintptr_t)p.temp)[x_offset];
  const float q = ((const float *)(uintptr_t)p.temp2)[x_offset];
  const float inverse_power = divnorm_power(q, -p.lrn_beta);
  const float old_y = p.output_beta == 0.0f
                          ? 0.0f
                          : p.output_beta * ((const float *)(uintptr_t)p.y)[y_offset];
  ((float *)(uintptr_t)p.y)[y_offset] =
      p.output_alpha * input * inverse_power + old_y;
}

extern "C" __global__ void
nvk_cudnn_divnorm_backward_f32_v1(nvk_cudnn_divnorm_params p) {
  const uint64_t index = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= divnorm_count(&p))
    return;
  uint32_t n, c, d, h, w;
  divnorm_coordinates(&p, index, &n, &c, &d, &h, &w);
  const uint32_t left = (p.window - 1u) / 2u;
  const uint32_t right = p.window - left - 1u;
  const uint32_t first_d = p.spatial_rank == 3
                               ? divnorm_lower_bound(d, p.dimensions[2], right)
                               : d;
  const uint32_t last_d = p.spatial_rank == 3
                              ? divnorm_upper_bound(d, p.dimensions[2], left)
                              : d;
  const uint32_t first_h = divnorm_lower_bound(h, p.dimensions[3], right);
  const uint32_t last_h = divnorm_upper_bound(h, p.dimensions[3], left);
  const uint32_t first_w = divnorm_lower_bound(w, p.dimensions[4], right);
  const uint32_t last_w = divnorm_upper_bound(w, p.dimensions[4], left);

  const float *input = (const float *)(uintptr_t)p.temp;
  const float *q_values = (const float *)(uintptr_t)p.temp2;
  const float *dy = (const float *)(uintptr_t)p.dy;
  const uint64_t residual_offset = divnorm_offset(n, c, d, h, w, p.x_strides);
  const uint64_t dy_offset = divnorm_offset(n, c, d, h, w, p.dy_strides);
  const float current_x = input[residual_offset];
  const float current_q = q_values[residual_offset];
  float gradient =
      dy[dy_offset] * divnorm_power(current_q, -p.lrn_beta);

  for (uint32_t out_d = first_d; out_d <= last_d; ++out_d)
    for (uint32_t out_h = first_h; out_h <= last_h; ++out_h)
      for (uint32_t out_w = first_w; out_w <= last_w; ++out_w) {
        const uint64_t out_offset =
            divnorm_offset(n, c, out_d, out_h, out_w, p.x_strides);
        const uint64_t out_dy_offset =
            divnorm_offset(n, c, out_d, out_h, out_w, p.dy_strides);
        const float out_q = q_values[out_offset];
        const float out_x = input[out_offset];
        const float out_mean = p.means == 0
            ? 0.0f
            : ((const float *)(uintptr_t)p.means)[out_offset];
        const float out_gradient = dy[out_dy_offset];
        const float q_derivative =
            2.0f * p.variance_scale * p.lrn_beta *
            (current_x - out_mean) *
            divnorm_power(out_q, -p.lrn_beta - 1.0f);
        gradient -= out_gradient * out_x * q_derivative;
      }

  const uint64_t dx_offset = divnorm_offset(n, c, d, h, w, p.dx_strides);
  float *dx = (float *)(uintptr_t)p.dx;
  const float old_dx = p.output_beta == 0.0f
                           ? 0.0f
                           : p.output_beta * dx[dx_offset];
  dx[dx_offset] = p.output_alpha * gradient + old_dx;

  if (p.d_means != 0) {
    float *d_means = (float *)(uintptr_t)p.d_means;
    float mean_gradient = 0.0f;
    if (p.means != 0) {
      const uint32_t mean_first_d = p.spatial_rank == 3
          ? divnorm_lower_bound(d, p.dimensions[2], left) : d;
      const uint32_t mean_last_d = p.spatial_rank == 3
          ? divnorm_upper_bound(d, p.dimensions[2], right) : d;
      const uint32_t mean_first_h =
          divnorm_lower_bound(h, p.dimensions[3], left);
      const uint32_t mean_last_h =
          divnorm_upper_bound(h, p.dimensions[3], right);
      const uint32_t mean_first_w =
          divnorm_lower_bound(w, p.dimensions[4], left);
      const uint32_t mean_last_w =
          divnorm_upper_bound(w, p.dimensions[4], right);
      const float center_mean =
          ((const float *)(uintptr_t)p.means)[residual_offset];
      float centered_sum = 0.0f;
      for (uint32_t out_d = mean_first_d; out_d <= mean_last_d; ++out_d)
        for (uint32_t out_h = mean_first_h; out_h <= mean_last_h; ++out_h)
          for (uint32_t out_w = mean_first_w; out_w <= mean_last_w; ++out_w) {
            const uint64_t out_offset = divnorm_offset(
                n, c, out_d, out_h, out_w, p.x_strides);
            centered_sum += input[out_offset] - center_mean;
          }
      mean_gradient =
          2.0f * p.variance_scale * p.lrn_beta * dy[dy_offset] *
          current_x * centered_sum *
          divnorm_power(current_q, -p.lrn_beta - 1.0f);
    }
    const float old_d_means =
        p.output_beta == 0.0f ? 0.0f : p.output_beta * d_means[dx_offset];
    d_means[dx_offset] = p.output_alpha * mean_gradient + old_d_means;
  }
}
