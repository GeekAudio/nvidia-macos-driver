#include "conv2d_backward_fft_f32_abi.h"

#include <stdint.h>

static __attribute__((device, always_inline)) inline uint64_t
nvk_conv2d_backward_fft_grid_stride(void) {
  return (uint64_t)gridDim.x * (uint64_t)blockDim.x;
}

static __attribute__((device, always_inline)) inline uint64_t
nvk_conv2d_backward_fft_first_index(void) {
  return (uint64_t)blockIdx.x * (uint64_t)blockDim.x +
         (uint64_t)threadIdx.x;
}

static __attribute__((device, always_inline)) inline bool
nvk_conv2d_backward_fft_mul_u64(uint64_t a, uint64_t b, uint64_t *product) {
  if (!product || (b != 0u && a > UINT64_MAX / b))
    return false;
  *product = a * b;
  return true;
}

static __attribute__((device, always_inline)) inline bool
nvk_conv2d_backward_fft_add_u64(uint64_t a, uint64_t b, uint64_t *sum) {
  if (!sum || a > UINT64_MAX - b)
    return false;
  *sum = a + b;
  return true;
}

static __attribute__((device, always_inline)) inline bool
nvk_conv2d_backward_fft_offset_2d(uint64_t y, uint64_t y_stride,
                                  uint64_t x, uint64_t x_stride,
                                  uint64_t *offset) {
  uint64_t y_offset = 0u, x_offset = 0u;
  return nvk_conv2d_backward_fft_mul_u64(y, y_stride, &y_offset) &&
         nvk_conv2d_backward_fft_mul_u64(x, x_stride, &x_offset) &&
         nvk_conv2d_backward_fft_add_u64(y_offset, x_offset, offset);
}

static __attribute__((device, always_inline)) inline bool
nvk_conv2d_backward_fft_signed_origin(uint64_t origin, uint64_t stride,
                                      uint64_t prepad, int64_t *result) {
  const uint64_t signed_max = UINT64_C(0x7fffffffffffffff);
  uint64_t position = 0u;
  if (!result || stride == 0u ||
      !nvk_conv2d_backward_fft_mul_u64(origin, stride, &position))
    return false;
  if (position >= prepad) {
    const uint64_t difference = position - prepad;
    if (difference > signed_max)
      return false;
    *result = (int64_t)difference;
    return true;
  }
  const uint64_t difference = prepad - position;
  if (difference > signed_max + 1u)
    return false;
  *result = difference == signed_max + 1u
                ? (int64_t)(-((int64_t)signed_max) - 1)
                : -(int64_t)difference;
  return true;
}

static __attribute__((device, always_inline)) inline bool
nvk_conv2d_backward_fft_real_area(
    const nvk_cudnn_conv2d_backward_fft_params &params, uint64_t *area) {
  return params.fft_h != 0u && params.fft_w != 0u &&
         nvk_conv2d_backward_fft_mul_u64(params.fft_h, params.fft_w, area);
}

extern "C" __global__ void
nvk_cudnn_conv2d_backward_fft_prepare_dy_tile_f32_v1(
    const nvk_cudnn_conv2d_backward_fft_params params) {
  uint64_t count = 0u;
  if (!params.dy || !params.dy_tile || params.stride_h == 0u ||
      params.stride_w == 0u || !nvk_conv2d_backward_fft_real_area(params, &count))
    return;

  const float *dy = (const float *)(uintptr_t)params.dy;
  float *tile = (float *)(uintptr_t)params.dy_tile;
  const uint64_t first = nvk_conv2d_backward_fft_first_index();
  const uint64_t step = nvk_conv2d_backward_fft_grid_stride();
  if (step == 0u)
    return;

  for (uint64_t index = first; index < count;) {
    const uint64_t y = index / params.fft_w;
    const uint64_t x = index % params.fft_w;
    float value = 0.0f;
    if (y % params.stride_h == 0u && x % params.stride_w == 0u) {
      const uint64_t tile_y = y / params.stride_h;
      const uint64_t tile_x = x / params.stride_w;
      if (tile_y < params.tile_dy_h && tile_x < params.tile_dy_w &&
          params.tile_origin_h <= params.dy_h &&
          params.tile_origin_w <= params.dy_w &&
          tile_y < params.dy_h - params.tile_origin_h &&
          tile_x < params.dy_w - params.tile_origin_w) {
        uint64_t source_y = 0u, source_x = 0u, source_offset = 0u;
        if (nvk_conv2d_backward_fft_add_u64(params.tile_origin_h, tile_y,
                                            &source_y) &&
            nvk_conv2d_backward_fft_add_u64(params.tile_origin_w, tile_x,
                                            &source_x) &&
            nvk_conv2d_backward_fft_offset_2d(
                source_y, params.dy_stride_h, source_x, params.dy_stride_w,
                &source_offset))
          value = dy[source_offset];
      }
    }
    tile[index] = value;
    if (step > UINT64_MAX - index)
      break;
    index += step;
  }
}

extern "C" __global__ void
nvk_cudnn_conv2d_backward_fft_prepare_filter_tile_f32_v1(
    const nvk_cudnn_conv2d_backward_fft_params params) {
  uint64_t count = 0u;
  if (!params.filter || !params.filter_tile || params.dilation_h == 0u ||
      params.dilation_w == 0u || !nvk_conv2d_backward_fft_real_area(params, &count) ||
      (params.convolution_mode !=
           NVK_CUDNN_CONV2D_BACKWARD_FFT_MODE_CROSS_CORRELATION &&
       params.convolution_mode !=
           NVK_CUDNN_CONV2D_BACKWARD_FFT_MODE_CONVOLUTION))
    return;

  uint64_t effective_h = 0u, effective_w = 0u;
  if (params.filter_h == 0u || params.filter_w == 0u ||
      !nvk_conv2d_backward_fft_mul_u64(params.filter_h - 1u,
                                       params.dilation_h, &effective_h) ||
      !nvk_conv2d_backward_fft_mul_u64(params.filter_w - 1u,
                                       params.dilation_w, &effective_w) ||
      effective_h == UINT64_MAX || effective_w == UINT64_MAX)
    return;
  ++effective_h;
  ++effective_w;

  const float *filter = (const float *)(uintptr_t)params.filter;
  float *tile = (float *)(uintptr_t)params.filter_tile;
  const uint64_t first = nvk_conv2d_backward_fft_first_index();
  const uint64_t step = nvk_conv2d_backward_fft_grid_stride();
  if (step == 0u)
    return;

  for (uint64_t index = first; index < count;) {
    const uint64_t y = index / params.fft_w;
    const uint64_t x = index % params.fft_w;
    float value = 0.0f;
    if (y < effective_h && x < effective_w &&
        y % params.dilation_h == 0u && x % params.dilation_w == 0u) {
      uint64_t filter_y = y / params.dilation_h;
      uint64_t filter_x = x / params.dilation_w;
      if (filter_y < params.filter_h && filter_x < params.filter_w) {
        if (params.convolution_mode ==
            NVK_CUDNN_CONV2D_BACKWARD_FFT_MODE_CONVOLUTION) {
          filter_y = params.filter_h - 1u - filter_y;
          filter_x = params.filter_w - 1u - filter_x;
        }
        uint64_t filter_offset = 0u;
        if (nvk_conv2d_backward_fft_offset_2d(
                filter_y, params.filter_stride_h, filter_x,
                params.filter_stride_w, &filter_offset))
          value = filter[filter_offset];
      }
    }
    tile[index] = value;
    if (step > UINT64_MAX - index)
      break;
    index += step;
  }
}

extern "C" __global__ void
nvk_cudnn_conv2d_backward_fft_accumulate_product_f32_v1(
    const nvk_cudnn_conv2d_backward_fft_params params) {
  if (!params.dy_spectrum || !params.filter_spectrum ||
      !params.product_spectrum || params.fft_h == 0u ||
      params.spectrum_pitch == 0u ||
      params.spectrum_pitch != params.fft_w / 2u + 1u)
    return;
  uint64_t count = 0u;
  if (!nvk_conv2d_backward_fft_mul_u64(params.fft_h,
                                       params.spectrum_pitch, &count))
    return;

  const nvk_cudnn_conv2d_backward_fft_complex_f32 *dy =
      (const nvk_cudnn_conv2d_backward_fft_complex_f32 *)(uintptr_t)
          params.dy_spectrum;
  const nvk_cudnn_conv2d_backward_fft_complex_f32 *filter =
      (const nvk_cudnn_conv2d_backward_fft_complex_f32 *)(uintptr_t)
          params.filter_spectrum;
  nvk_cudnn_conv2d_backward_fft_complex_f32 *product =
      (nvk_cudnn_conv2d_backward_fft_complex_f32 *)(uintptr_t)
          params.product_spectrum;
  const uint64_t first = nvk_conv2d_backward_fft_first_index();
  const uint64_t step = nvk_conv2d_backward_fft_grid_stride();
  if (step == 0u)
    return;

  for (uint64_t index = first; index < count;) {
    const nvk_cudnn_conv2d_backward_fft_complex_f32 a = dy[index];
    const nvk_cudnn_conv2d_backward_fft_complex_f32 b = filter[index];
    const float real = a.x * b.x - a.y * b.y;
    const float imag = a.x * b.y + a.y * b.x;
    if (params.accumulate == NVK_CUDNN_CONV2D_BACKWARD_FFT_ACCUMULATE) {
      product[index].x += real;
      product[index].y += imag;
    } else {
      product[index].x = real;
      product[index].y = imag;
    }
    if (step > UINT64_MAX - index)
      break;
    index += step;
  }
}

extern "C" __global__ void
nvk_cudnn_conv2d_backward_fft_add_dx_tile_f32_v1(
    const nvk_cudnn_conv2d_backward_fft_params params) {
  uint64_t fft_area = 0u;
  if (!params.dx || !params.inverse_tile || params.stride_h == 0u ||
      params.stride_w == 0u || params.tile_dy_h == 0u ||
      params.tile_dy_w == 0u || params.filter_h == 0u ||
      params.filter_w == 0u ||
      !nvk_conv2d_backward_fft_real_area(params, &fft_area))
    return;

  uint64_t support_h = 0u, support_w = 0u;
  uint64_t filter_extent_h = 0u, filter_extent_w = 0u;
  if (!nvk_conv2d_backward_fft_mul_u64(params.tile_dy_h - 1u,
                                       params.stride_h, &support_h) ||
      !nvk_conv2d_backward_fft_mul_u64(params.tile_dy_w - 1u,
                                       params.stride_w, &support_w) ||
      !nvk_conv2d_backward_fft_mul_u64(params.filter_h - 1u,
                                       params.dilation_h, &filter_extent_h) ||
      !nvk_conv2d_backward_fft_mul_u64(params.filter_w - 1u,
                                       params.dilation_w, &filter_extent_w) ||
      filter_extent_h == UINT64_MAX || filter_extent_w == UINT64_MAX ||
      support_h > UINT64_MAX - filter_extent_h - 1u ||
      support_w > UINT64_MAX - filter_extent_w - 1u)
    return;
  support_h += filter_extent_h + 1u;
  support_w += filter_extent_w + 1u;
  if (support_h > params.fft_h || support_w > params.fft_w)
    return;
  uint64_t count = 0u;
  if (!nvk_conv2d_backward_fft_mul_u64(support_h, support_w, &count))
    return;

  const float *inverse = (const float *)(uintptr_t)params.inverse_tile;
  float *dx = (float *)(uintptr_t)params.dx;
  const uint64_t first = nvk_conv2d_backward_fft_first_index();
  const uint64_t step = nvk_conv2d_backward_fft_grid_stride();
  if (step == 0u)
    return;

  int64_t origin_y = 0, origin_x = 0;
  if (!nvk_conv2d_backward_fft_signed_origin(
          params.tile_origin_h, params.stride_h, params.prepad_h, &origin_y) ||
      !nvk_conv2d_backward_fft_signed_origin(
          params.tile_origin_w, params.stride_w, params.prepad_w, &origin_x))
    return;
  (void)fft_area; /* alpha is pre-scaled by the host using this area. */

  for (uint64_t index = first; index < count;) {
    const uint64_t local_y = index / support_w;
    const uint64_t local_x = index % support_w;
    const bool local_coords_fit =
        local_y <= UINT64_C(0x7fffffffffffffff) &&
        local_x <= UINT64_C(0x7fffffffffffffff) &&
        origin_y <= INT64_MAX - (int64_t)local_y &&
        origin_x <= INT64_MAX - (int64_t)local_x;
    if (local_coords_fit) {
      const int64_t output_y = origin_y + (int64_t)local_y;
      const int64_t output_x = origin_x + (int64_t)local_x;
      if (output_y >= 0 && output_x >= 0 &&
          (uint64_t)output_y < params.dx_h &&
          (uint64_t)output_x < params.dx_w) {
        const uint64_t inverse_index = local_y * params.fft_w + local_x;
        uint64_t dx_index = 0u;
        if (nvk_conv2d_backward_fft_offset_2d(
                (uint64_t)output_y, params.dx_stride_h, (uint64_t)output_x,
                params.dx_stride_w, &dx_index))
          dx[dx_index] += params.alpha * inverse[inverse_index];
      }
    }
    if (step > UINT64_MAX - index)
      break;
    index += step;
  }
}
