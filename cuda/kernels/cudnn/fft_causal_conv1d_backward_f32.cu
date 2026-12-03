#include "fft_causal_conv1d_backward_f32_abi.h"

#include <stdint.h>

static __attribute__((device, always_inline)) inline uint64_t
nvk_fft_causal_bwd_grid_stride(void) {
  return (uint64_t)gridDim.x * blockDim.x;
}

static __attribute__((device, always_inline)) inline uint64_t
nvk_fft_causal_bwd_row(const nvk_cudnn_fft_causal_conv1d_backward_params *p) {
  return ((uint64_t)p->batch_index * p->dim + p->channel) * p->seq_len;
}

extern "C" __global__ void
nvk_cudnn_fft_causal_conv1d_bwd_prepare_filter_f32_v1(
    const nvk_cudnn_fft_causal_conv1d_backward_params p) {
  const uint64_t first = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t step = nvk_fft_causal_bwd_grid_stride();
  const float *weight = (const float *)(uintptr_t)p.weight;
  float *filter = (float *)(uintptr_t)p.filter_padded;
  for (uint64_t i = first; i < p.fft_len; i += step) {
    filter[i] = i < p.kernel_size
                    ? weight[(uint64_t)p.channel * p.kernel_size + i]
                    : 0.0f;
  }
}

extern "C" __global__ void
nvk_cudnn_fft_causal_conv1d_bwd_prepare_dx_window_f32_v1(
    const nvk_cudnn_fft_causal_conv1d_backward_params p) {
  const uint64_t first = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t step = nvk_fft_causal_bwd_grid_stride();
  const float *dy = (const float *)(uintptr_t)p.dy;
  float *input = (float *)(uintptr_t)p.fft_input;
  const uint64_t base = (uint64_t)p.tile * p.kernel_size;
  const uint64_t row = nvk_fft_causal_bwd_row(&p);
  for (uint64_t i = first; i < p.fft_len; i += step) {
    const uint64_t t = base + i;
    input[i] = t < p.seq_len ? dy[row + t] : 0.0f;
  }
}

extern "C" __global__ void
nvk_cudnn_fft_causal_conv1d_bwd_multiply_dx_f32_v1(
    const nvk_cudnn_fft_causal_conv1d_backward_params p) {
  const uint64_t count = (uint64_t)p.kernel_size + 1u;
  const uint64_t first = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t step = nvk_fft_causal_bwd_grid_stride();
  nvk_cudnn_fft_causal_complex_f32 *dy_spectrum = (nvk_cudnn_fft_causal_complex_f32 *)(uintptr_t)p.spectrum_a;
  const nvk_cudnn_fft_causal_complex_f32 *weight_spectrum =
      (const nvk_cudnn_fft_causal_complex_f32 *)(uintptr_t)p.filter_spectrum;
  for (uint64_t k = first; k < count; k += step) {
    const nvk_cudnn_fft_causal_complex_f32 a = dy_spectrum[k];
    const nvk_cudnn_fft_causal_complex_f32 b = weight_spectrum[k];
    dy_spectrum[k].x = a.x * b.x + a.y * b.y;
    dy_spectrum[k].y = a.y * b.x - a.x * b.y;
  }
}

extern "C" __global__ void
nvk_cudnn_fft_causal_conv1d_bwd_write_dx_f32_v1(
    const nvk_cudnn_fft_causal_conv1d_backward_params p) {
  const uint64_t first = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t step = nvk_fft_causal_bwd_grid_stride();
  const float *inverse = (const float *)(uintptr_t)p.fft_output;
  float *dx = (float *)(uintptr_t)p.dx;
  const uint64_t base = (uint64_t)p.tile * p.kernel_size;
  const uint64_t row = nvk_fft_causal_bwd_row(&p);
  const float scale = 1.0f / (float)p.fft_len;
  for (uint64_t i = first; i < p.kernel_size; i += step)
    dx[row + base + i] = inverse[i] * scale;
}

extern "C" __global__ void
nvk_cudnn_fft_causal_conv1d_bwd_prepare_dw_x_f32_v1(
    const nvk_cudnn_fft_causal_conv1d_backward_params p) {
  const uint64_t first = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t step = nvk_fft_causal_bwd_grid_stride();
  const float *x = (const float *)(uintptr_t)p.x;
  float *input = (float *)(uintptr_t)p.fft_input;
  const int64_t base = (int64_t)((uint64_t)p.tile * p.kernel_size) -
                       (int64_t)p.kernel_size;
  const uint64_t row = nvk_fft_causal_bwd_row(&p);
  for (uint64_t i = first; i < p.fft_len; i += step) {
    const int64_t t = base + (int64_t)i;
    input[i] = t >= 0 && t < (int64_t)p.seq_len ? x[row + (uint64_t)t] : 0.0f;
  }
}

extern "C" __global__ void
nvk_cudnn_fft_causal_conv1d_bwd_prepare_dw_dy_f32_v1(
    const nvk_cudnn_fft_causal_conv1d_backward_params p) {
  const uint64_t first = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t step = nvk_fft_causal_bwd_grid_stride();
  const float *dy = (const float *)(uintptr_t)p.dy;
  float *input = (float *)(uintptr_t)p.fft_input;
  const uint64_t base = (uint64_t)p.tile * p.kernel_size;
  const uint64_t row = nvk_fft_causal_bwd_row(&p);
  for (uint64_t i = first; i < p.fft_len; i += step)
    input[i] = i < p.kernel_size ? dy[row + base + i] : 0.0f;
}

extern "C" __global__ void
nvk_cudnn_fft_causal_conv1d_bwd_multiply_dw_f32_v1(
    const nvk_cudnn_fft_causal_conv1d_backward_params p) {
  const uint64_t count = (uint64_t)p.kernel_size + 1u;
  const uint64_t first = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t step = nvk_fft_causal_bwd_grid_stride();
  nvk_cudnn_fft_causal_complex_f32 *x_spectrum = (nvk_cudnn_fft_causal_complex_f32 *)(uintptr_t)p.spectrum_a;
  const nvk_cudnn_fft_causal_complex_f32 *dy_spectrum = (const nvk_cudnn_fft_causal_complex_f32 *)(uintptr_t)p.spectrum_b;
  for (uint64_t k = first; k < count; k += step) {
    const nvk_cudnn_fft_causal_complex_f32 a = x_spectrum[k];
    const nvk_cudnn_fft_causal_complex_f32 b = dy_spectrum[k];
    x_spectrum[k].x = a.x * b.x + a.y * b.y;
    x_spectrum[k].y = a.y * b.x - a.x * b.y;
  }
}

extern "C" __global__ void
nvk_cudnn_fft_causal_conv1d_bwd_store_dw_partial_f32_v1(
    const nvk_cudnn_fft_causal_conv1d_backward_params p) {
  const uint64_t first = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t step = nvk_fft_causal_bwd_grid_stride();
  const float *inverse = (const float *)(uintptr_t)p.fft_output;
  float *partials = (float *)(uintptr_t)p.dweight_partials;
  const uint64_t batch_tile =
      (uint64_t)p.batch_index * p.tile_count + p.tile;
  const uint64_t output_base =
      (batch_tile * p.dim + p.channel) * p.kernel_size;
  const float scale = 1.0f / (float)p.fft_len;
  for (uint64_t tap = first; tap < p.kernel_size; tap += step)
    partials[output_base + tap] =
        inverse[(uint64_t)p.kernel_size - tap] * scale;
}

extern "C" __global__ void
nvk_cudnn_fft_causal_conv1d_bwd_reduce_dw_f32_v1(
    const nvk_cudnn_fft_causal_conv1d_backward_params p) {
  const uint64_t first = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t step = nvk_fft_causal_bwd_grid_stride();
  const float *partials = (const float *)(uintptr_t)p.dweight_partials;
  float *dweight = (float *)(uintptr_t)p.dweight;
  for (uint64_t tap = first; tap < p.kernel_size; tap += step) {
    float sum = 0.0f;
    for (uint32_t batch_tile = 0; batch_tile < p.batch * p.tile_count;
         ++batch_tile) {
      const uint64_t partial_index =
          ((uint64_t)batch_tile * p.dim + p.channel) * p.kernel_size + tap;
      sum += partials[partial_index];
    }
    dweight[(uint64_t)p.channel * p.kernel_size + tap] = sum;
  }
}
