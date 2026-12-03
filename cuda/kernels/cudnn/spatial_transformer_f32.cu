#include "spatial_transformer_f32_abi.h"

#include <stdint.h>

#define NVK_CUDNN_ST_DEVICE_INLINE \
  static __attribute__((device, always_inline)) inline

struct nvk_cudnn_st_sample_result {
  float value;
  float dx;
  float dy;
};

NVK_CUDNN_ST_DEVICE_INLINE uint64_t nvk_cudnn_st_tensor_offset(
    uint32_t n, uint32_t c, uint32_t h, uint32_t w,
    const uint32_t strides[4]) {
  return (uint64_t)n * strides[0] + (uint64_t)c * strides[1] +
         (uint64_t)h * strides[2] + (uint64_t)w * strides[3];
}

NVK_CUDNN_ST_DEVICE_INLINE float nvk_cudnn_st_load_zero_padded(
    const float *input, int64_t n, int64_t c, int64_t h, int64_t w,
    uint32_t height, uint32_t width, const uint32_t strides[4]) {
  if (h < 0 || h >= height || w < 0 || w >= width)
    return 0.0f;
  const uint64_t offset = (uint64_t)n * strides[0] +
                          (uint64_t)c * strides[1] +
                          (uint64_t)h * strides[2] +
                          (uint64_t)w * strides[3];
  return input[offset];
}

NVK_CUDNN_ST_DEVICE_INLINE nvk_cudnn_st_sample_result
nvk_cudnn_st_bilinear_sample(const float *input, const float *grid,
                             uint32_t n, uint32_t c, uint32_t h, uint32_t w,
                             uint32_t height, uint32_t width,
                             const uint32_t strides[4]) {
  const uint64_t pixel = ((uint64_t)n * height + h) * width + w;
  const float normalized_x = grid[pixel * 2u];
  const float normalized_y = grid[pixel * 2u + 1u];
  const float source_x = (normalized_x + 1.0f) *
                         (float)(width - 1u) * 0.5f;
  const float source_y = (normalized_y + 1.0f) *
                         (float)(height - 1u) * 0.5f;
  /* The normalized-coordinate mapping and zero-padded edge derivatives are
   * derived semantics. NVIDIA's 9.28.1 API docs specify 2D bilinear sampling,
   * but do not define coordinate normalization or out-of-range gradients. */
  if (!(source_x >= -1.0f && source_x < (float)width &&
        source_y >= -1.0f && source_y < (float)height))
    return {0.0f, 0.0f, 0.0f};
  const int64_t x0 = (int64_t)__builtin_floorf(source_x);
  const int64_t y0 = (int64_t)__builtin_floorf(source_y);
  const int64_t x1 = x0 + 1;
  const int64_t y1 = y0 + 1;
  const float dx = source_x - (float)x0;
  const float dy = source_y - (float)y0;

  const float v00 = nvk_cudnn_st_load_zero_padded(
      input, n, c, y0, x0, height, width, strides);
  const float v01 = nvk_cudnn_st_load_zero_padded(
      input, n, c, y0, x1, height, width, strides);
  const float v10 = nvk_cudnn_st_load_zero_padded(
      input, n, c, y1, x0, height, width, strides);
  const float v11 = nvk_cudnn_st_load_zero_padded(
      input, n, c, y1, x1, height, width, strides);

  const float top = v00 + dx * (v01 - v00);
  const float bottom = v10 + dx * (v11 - v10);
  const float value = top + dy * (bottom - top);
  const float gradient_x = (1.0f - dy) * (v01 - v00) +
                           dy * (v11 - v10);
  const float gradient_y = (1.0f - dx) * (v10 - v00) +
                           dx * (v11 - v01);
  return {value, gradient_x, gradient_y};
}

NVK_CUDNN_ST_DEVICE_INLINE void nvk_cudnn_st_atomic_add(float *address,
                                                       float value) {
  float ignored;
  asm volatile("atom.global.add.f32 %0, [%1], %2;"
               : "=f"(ignored)
               : "l"(address), "f"(value)
               : "memory");
}

extern "C" __global__ void nvk_cudnn_st_grid_forward_f32_v1(
    const nvk_cudnn_st_grid_params params) {
  const uint64_t count = (uint64_t)params.n * params.h * params.w;
  const uint64_t first = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t step = (uint64_t)gridDim.x * blockDim.x;
  const float *theta = (const float *)(uintptr_t)params.theta;
  float *grid = (float *)(uintptr_t)params.grid;
  for (uint64_t pixel = first; pixel < count; pixel += step) {
    const uint32_t w = (uint32_t)(pixel % params.w);
    const uint32_t h = (uint32_t)((pixel / params.w) % params.h);
    const uint32_t n = (uint32_t)(pixel / ((uint64_t)params.h * params.w));
    const float x = params.w > 1u
                        ? 2.0f * (float)w / (float)(params.w - 1u) - 1.0f
                        : 0.0f;
    const float y = params.h > 1u
                        ? 2.0f * (float)h / (float)(params.h - 1u) - 1.0f
                        : 0.0f;
    const float *affine = theta + (uint64_t)n * 6u;
    grid[pixel * 2u] = affine[0] * x + affine[1] * y + affine[2];
    grid[pixel * 2u + 1u] = affine[3] * x + affine[4] * y + affine[5];
  }
}

extern "C" __global__ void nvk_cudnn_st_grid_backward_f32_v1(
    const nvk_cudnn_st_grid_params params) {
  const uint64_t count = (uint64_t)params.n * 6u;
  const uint64_t first = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t step = (uint64_t)gridDim.x * blockDim.x;
  const float *dgrid = (const float *)(uintptr_t)params.grid;
  float *dtheta = (float *)(uintptr_t)params.theta;
  for (uint64_t item = first; item < count; item += step) {
    const uint32_t n = (uint32_t)(item / 6u);
    const uint32_t coefficient = (uint32_t)(item % 6u);
    const uint32_t row = coefficient / 3u;
    const uint32_t column = coefficient % 3u;
    float sum = 0.0f;
    for (uint32_t h = 0; h < params.h; ++h) {
      const float y = params.h > 1u
                          ? 2.0f * (float)h / (float)(params.h - 1u) - 1.0f
                          : 0.0f;
      for (uint32_t w = 0; w < params.w; ++w) {
        const float x = params.w > 1u
                            ? 2.0f * (float)w / (float)(params.w - 1u) - 1.0f
                            : 0.0f;
        const uint64_t pixel = ((uint64_t)n * params.h + h) * params.w + w;
        const float basis = column == 0u ? x : column == 1u ? y : 1.0f;
        sum += dgrid[pixel * 2u + row] * basis;
      }
    }
    dtheta[item] = sum;
  }
}

extern "C" __global__ void nvk_cudnn_st_sampler_forward_f32_v1(
    const nvk_cudnn_st_sampler_forward_params params) {
  const uint64_t count = (uint64_t)params.n * params.c * params.h * params.w;
  const uint64_t first = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t step = (uint64_t)gridDim.x * blockDim.x;
  const float *x = (const float *)(uintptr_t)params.x;
  const float *grid = (const float *)(uintptr_t)params.grid;
  float *y = (float *)(uintptr_t)params.y;
  const uint64_t channel_plane = (uint64_t)params.h * params.w;
  const uint64_t batch_plane = (uint64_t)params.c * channel_plane;
  for (uint64_t index = first; index < count; index += step) {
    const uint32_t n = (uint32_t)(index / batch_plane);
    const uint64_t in_batch = index % batch_plane;
    const uint32_t c = (uint32_t)(in_batch / channel_plane);
    const uint64_t in_channel = in_batch % channel_plane;
    const uint32_t h = (uint32_t)(in_channel / params.w);
    const uint32_t w = (uint32_t)(in_channel % params.w);
    const nvk_cudnn_st_sample_result sample = nvk_cudnn_st_bilinear_sample(
        x, grid, n, c, h, w, params.h, params.w, params.x_strides);
    const uint64_t output_offset = nvk_cudnn_st_tensor_offset(
        n, c, h, w, params.y_strides);
    const float prior = params.beta == 0.0f ? 0.0f
                                            : params.beta * y[output_offset];
    y[output_offset] = params.alpha * sample.value + prior;
  }
}

extern "C" __global__ void nvk_cudnn_st_sampler_backward_init_f32_v1(
    const nvk_cudnn_st_sampler_backward_params params) {
  const uint64_t count = (uint64_t)params.n * params.c * params.h * params.w;
  const uint64_t first = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t step = (uint64_t)gridDim.x * blockDim.x;
  float *dx = (float *)(uintptr_t)params.dx;
  const uint64_t channel_plane = (uint64_t)params.h * params.w;
  const uint64_t batch_plane = (uint64_t)params.c * channel_plane;
  for (uint64_t index = first; index < count; index += step) {
    const uint32_t n = (uint32_t)(index / batch_plane);
    const uint64_t in_batch = index % batch_plane;
    const uint32_t c = (uint32_t)(in_batch / channel_plane);
    const uint64_t in_channel = in_batch % channel_plane;
    const uint32_t h = (uint32_t)(in_channel / params.w);
    const uint32_t w = (uint32_t)(in_channel % params.w);
    const uint64_t offset = nvk_cudnn_st_tensor_offset(
        n, c, h, w, params.dx_strides);
    dx[offset] = params.beta_dx == 0.0f ? 0.0f
                                        : params.beta_dx * dx[offset];
  }
}

extern "C" __global__ void nvk_cudnn_st_sampler_backward_f32_v1(
    const nvk_cudnn_st_sampler_backward_params params) {
  const uint64_t pixel_count = (uint64_t)params.n * params.h * params.w;
  const uint64_t first = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t step = (uint64_t)gridDim.x * blockDim.x;
  const float *x = (const float *)(uintptr_t)params.x;
  float *dx = (float *)(uintptr_t)params.dx;
  const float *dy = (const float *)(uintptr_t)params.dy;
  const float *grid = (const float *)(uintptr_t)params.grid;
  float *dgrid = (float *)(uintptr_t)params.dgrid;
  const uint32_t channel_count = params.c;
  for (uint64_t pixel = first; pixel < pixel_count; pixel += step) {
    const uint32_t w = (uint32_t)(pixel % params.w);
    const uint32_t h = (uint32_t)((pixel / params.w) % params.h);
    const uint32_t n = (uint32_t)(pixel / ((uint64_t)params.h * params.w));
    const float normalized_x = grid[pixel * 2u];
    const float normalized_y = grid[pixel * 2u + 1u];
    const float source_x = (normalized_x + 1.0f) *
                           (float)(params.w - 1u) * 0.5f;
    const float source_y = (normalized_y + 1.0f) *
                           (float)(params.h - 1u) * 0.5f;
    if (!(source_x >= -1.0f && source_x < (float)params.w &&
          source_y >= -1.0f && source_y < (float)params.h)) {
      const float prior_x = params.beta_dgrid == 0.0f
                                ? 0.0f
                                : params.beta_dgrid * dgrid[pixel * 2u];
      const float prior_y = params.beta_dgrid == 0.0f
                                ? 0.0f
                                : params.beta_dgrid * dgrid[pixel * 2u + 1u];
      dgrid[pixel * 2u] = prior_x;
      dgrid[pixel * 2u + 1u] = prior_y;
      continue;
    }
    const int64_t x0 = (int64_t)__builtin_floorf(source_x);
    const int64_t y0 = (int64_t)__builtin_floorf(source_y);
    const int64_t x1 = x0 + 1;
    const int64_t y1 = y0 + 1;
    const float frac_x = source_x - (float)x0;
    const float frac_y = source_y - (float)y0;
    float grid_gradient_x = 0.0f;
    float grid_gradient_y = 0.0f;
    for (uint32_t c = 0; c < channel_count; ++c) {
      const uint64_t input_gradient = nvk_cudnn_st_tensor_offset(
          n, c, h, w, params.dy_strides);
      const float gradient = params.alpha_dx * dy[input_gradient];
      const uint64_t input_base = (uint64_t)n * params.dx_strides[0] +
                                  (uint64_t)c * params.dx_strides[1];
      const float v00 = nvk_cudnn_st_load_zero_padded(
          x, n, c, y0, x0, params.h, params.w, params.x_strides);
      const float v01 = nvk_cudnn_st_load_zero_padded(
          x, n, c, y0, x1, params.h, params.w, params.x_strides);
      const float v10 = nvk_cudnn_st_load_zero_padded(
          x, n, c, y1, x0, params.h, params.w, params.x_strides);
      const float v11 = nvk_cudnn_st_load_zero_padded(
          x, n, c, y1, x1, params.h, params.w, params.x_strides);
      const float weight00 = (1.0f - frac_x) * (1.0f - frac_y);
      const float weight01 = frac_x * (1.0f - frac_y);
      const float weight10 = (1.0f - frac_x) * frac_y;
      const float weight11 = frac_x * frac_y;
      if (y0 >= 0 && y0 < params.h && x0 >= 0 && x0 < params.w)
        nvk_cudnn_st_atomic_add(
            dx + input_base + (uint64_t)y0 * params.dx_strides[2] +
                (uint64_t)x0 * params.dx_strides[3],
            gradient * weight00);
      if (y0 >= 0 && y0 < params.h && x1 >= 0 && x1 < params.w)
        nvk_cudnn_st_atomic_add(
            dx + input_base + (uint64_t)y0 * params.dx_strides[2] +
                (uint64_t)x1 * params.dx_strides[3],
            gradient * weight01);
      if (y1 >= 0 && y1 < params.h && x0 >= 0 && x0 < params.w)
        nvk_cudnn_st_atomic_add(
            dx + input_base + (uint64_t)y1 * params.dx_strides[2] +
                (uint64_t)x0 * params.dx_strides[3],
            gradient * weight10);
      if (y1 >= 0 && y1 < params.h && x1 >= 0 && x1 < params.w)
        nvk_cudnn_st_atomic_add(
            dx + input_base + (uint64_t)y1 * params.dx_strides[2] +
                (uint64_t)x1 * params.dx_strides[3],
            gradient * weight11);
      const float sample_dx =
          (1.0f - frac_y) * (v01 - v00) + frac_y * (v11 - v10);
      const float sample_dy =
          (1.0f - frac_x) * (v10 - v00) + frac_x * (v11 - v01);
      grid_gradient_x += dy[input_gradient] * sample_dx *
                         (float)(params.w - 1u) * 0.5f;
      grid_gradient_y += dy[input_gradient] * sample_dy *
                         (float)(params.h - 1u) * 0.5f;
    }
    const float prior_x = params.beta_dgrid == 0.0f
                              ? 0.0f
                              : params.beta_dgrid * dgrid[pixel * 2u];
    const float prior_y = params.beta_dgrid == 0.0f
                              ? 0.0f
                              : params.beta_dgrid * dgrid[pixel * 2u + 1u];
    dgrid[pixel * 2u] = params.alpha_dgrid * grid_gradient_x + prior_x;
    dgrid[pixel * 2u + 1u] = params.alpha_dgrid * grid_gradient_y + prior_y;
  }
}

#undef NVK_CUDNN_ST_DEVICE_INLINE
