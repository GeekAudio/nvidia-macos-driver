#include "longfft_causal_conv1d_f32_abi.h"

#include <stdint.h>

static __attribute__((device, always_inline)) inline uint64_t
nvk_longfft_causal_grid_stride(void) {
  return (uint64_t)gridDim.x * blockDim.x;
}

extern "C" __global__ void
nvk_cudnn_longfft_causal_conv1d_prepare_filter_f32_v1(
    const nvk_cudnn_longfft_causal_conv1d_params params) {
  const uint64_t count = params.fft_len;
  const uint64_t first = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t step = nvk_longfft_causal_grid_stride();
  const float *weight = (const float *)(uintptr_t)params.weight;
  float *padded = (float *)(uintptr_t)params.filter_padded;
  for (uint64_t index = first; index < count; index += step) {
    padded[index] = index < params.kernel_size
                        ? weight[(uint64_t)params.channel * params.kernel_size +
                                 index]
                        : 0.0f;
  }
}

extern "C" __global__ void
nvk_cudnn_longfft_causal_conv1d_prepare_tiles_f32_v1(
    const nvk_cudnn_longfft_causal_conv1d_params params) {
  const uint64_t count = (uint64_t)params.batch * params.tile_count *
                         params.fft_len;
  const uint64_t first = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t step = nvk_longfft_causal_grid_stride();
  const float *x = (const float *)(uintptr_t)params.x;
  float *tiles = (float *)(uintptr_t)params.input_tiles;
  for (uint64_t index = first; index < count; index += step) {
    const uint32_t offset = (uint32_t)(index % params.fft_len);
    const uint64_t tile = index / params.fft_len;
    const uint32_t time_tile = (uint32_t)(tile % params.tile_count);
    const uint32_t n = (uint32_t)(tile / params.tile_count);
    if (offset < params.kernel_size) {
      const uint64_t input_index =
          ((uint64_t)n * params.dim + params.channel) * params.seq_len +
          (uint64_t)time_tile * params.kernel_size + offset;
      tiles[index] = x[input_index];
    } else {
      tiles[index] = 0.0f;
    }
  }
}

extern "C" __global__ void nvk_cudnn_longfft_causal_conv1d_multiply_f32_v1(
    const nvk_cudnn_longfft_causal_conv1d_params params) {
  const uint64_t half_len = (uint64_t)params.kernel_size + 1u;
  const uint64_t count =
      (uint64_t)params.batch * params.tile_count * half_len;
  const uint64_t first = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t step = nvk_longfft_causal_grid_stride();
  nvk_cudnn_longfft_causal_complex_f32 *spectrum =
      (nvk_cudnn_longfft_causal_complex_f32 *)(uintptr_t)params.input_spectrum;
  nvk_cudnn_longfft_causal_complex_f32 *product =
      (nvk_cudnn_longfft_causal_complex_f32 *)(uintptr_t)params.product_spectrum;
  const nvk_cudnn_longfft_causal_complex_f32 *filter =
      (const nvk_cudnn_longfft_causal_complex_f32 *)(uintptr_t)
          params.filter_spectrum;
  for (uint64_t index = first; index < count; index += step) {
    const uint64_t row = index / half_len;
    const uint64_t bin = index % half_len;
    const uint64_t spectrum_index =
        row * params.spectrum_stride_bins + bin;
    const nvk_cudnn_longfft_causal_complex_f32 a = spectrum[spectrum_index];
    const uint64_t filter_index = params.filter_stride_bins == 0
                                      ? bin
                                      : row * params.filter_stride_bins + bin;
    const nvk_cudnn_longfft_causal_complex_f32 b = filter[filter_index];
    float real = 0.0f;
    float imag = 0.0f;
    if (params.conjugate_mode == NVK_CUDNN_LONGFFT_MULTIPLY_CONJ_FILTER) {
      real = a.x * b.x + a.y * b.y;
      imag = a.y * b.x - a.x * b.y;
    } else if (params.conjugate_mode ==
               NVK_CUDNN_LONGFFT_MULTIPLY_CONJ_INPUT) {
      real = a.x * b.x + a.y * b.y;
      imag = a.x * b.y - a.y * b.x;
    } else {
      real = a.x * b.x - a.y * b.y;
      imag = a.x * b.y + a.y * b.x;
    }
    if (params.product_spectrum) {
      const uint64_t product_index =
          row * params.spectrum_stride_bins + bin;
      product[product_index].x = real;
      product[product_index].y = imag;
    } else {
      spectrum[spectrum_index].x = real;
      spectrum[spectrum_index].y = imag;
    }
  }
}

extern "C" __global__ void
nvk_cudnn_longfft_causal_conv1d_reduce_dweight_f32_v1(
    const nvk_cudnn_longfft_causal_conv1d_params params) {
  const uint64_t count = params.kernel_size;
  const uint64_t first = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t step = nvk_longfft_causal_grid_stride();
  const float *convolution = (const float *)(uintptr_t)params.convolution_tiles;
  float *dweight = (float *)(uintptr_t)params.dweight;
  const float scale = 1.0f / (float)params.fft_len;
  for (uint64_t tap = first; tap < count; tap += step) {
    float sum = 0.0f;
    for (uint32_t n = 0; n < params.batch; ++n)
      sum += convolution[(uint64_t)n * params.fft_len + tap];
    dweight[(uint64_t)params.channel * params.kernel_size + tap] = sum * scale;
  }
}

extern "C" __global__ void nvk_cudnn_longfft_causal_conv1d_combine_f32_v1(
    const nvk_cudnn_longfft_causal_conv1d_params params) {
  const uint64_t count = (uint64_t)params.batch * params.seq_len;
  const uint64_t first = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t step = nvk_longfft_causal_grid_stride();
  const float *tiles = (const float *)(uintptr_t)params.convolution_tiles;
  float *y = (float *)(uintptr_t)params.y;
  const float scale = 1.0f / (float)params.fft_len;
  for (uint64_t index = first; index < count; index += step) {
    const uint32_t t = (uint32_t)(index % params.seq_len);
    const uint32_t n = (uint32_t)(index / params.seq_len);
    const uint32_t tile = t / params.kernel_size;
    const uint32_t offset = t % params.kernel_size;
    const uint64_t tile_base =
        ((uint64_t)n * params.tile_count + tile) * params.fft_len;
    float value = tiles[tile_base + offset];
    if (tile > 0)
      value += tiles[tile_base - params.fft_len + offset + params.kernel_size];
    const uint64_t output_index =
        ((uint64_t)n * params.dim + params.channel) * params.seq_len + t;
    y[output_index] = value * scale;
  }
}
