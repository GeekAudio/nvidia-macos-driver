#ifndef NVK_CUDNN_LONGFFT_CAUSAL_CONV1D_F32_ABI_H
#define NVK_CUDNN_LONGFFT_CAUSAL_CONV1D_F32_ABI_H

#include <stddef.h>
#include <stdint.h>

#define NVK_CUDNN_LONGFFT_CAUSAL_CONV1D_BLOCK_SIZE 128u
#define NVK_CUDNN_LONGFFT_MULTIPLY_DIRECT 0u
#define NVK_CUDNN_LONGFFT_MULTIPLY_CONJ_FILTER 1u
#define NVK_CUDNN_LONGFFT_MULTIPLY_CONJ_INPUT 2u

typedef struct nvk_cudnn_longfft_causal_complex_f32 {
  float x;
  float y;
} nvk_cudnn_longfft_causal_complex_f32;

typedef struct nvk_cudnn_longfft_causal_conv1d_params {
  uint64_t x;
  uint64_t weight;
  uint64_t y;
  uint64_t input_tiles;
  uint64_t input_spectrum;
  uint64_t filter_padded;
  uint64_t filter_spectrum;
  uint64_t convolution_tiles;
  uint64_t product_spectrum;
  uint64_t dweight;
  uint32_t batch;
  uint32_t dim;
  uint32_t seq_len;
  uint32_t kernel_size;
  uint32_t tile_count;
  uint32_t fft_len;
  uint32_t channel;
  uint32_t spectrum_stride_bins;
  uint32_t conjugate_mode;
  uint32_t filter_stride_bins;
} nvk_cudnn_longfft_causal_conv1d_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cudnn_longfft_causal_conv1d_params) == 120,
              "FFT causal convolution kernel parameter ABI");
static_assert(alignof(nvk_cudnn_longfft_causal_conv1d_params) == 8,
              "FFT causal convolution kernel parameter alignment");
#else
_Static_assert(sizeof(nvk_cudnn_longfft_causal_conv1d_params) == 120,
               "FFT causal convolution kernel parameter ABI");
_Static_assert(_Alignof(nvk_cudnn_longfft_causal_conv1d_params) == 8,
               "FFT causal convolution kernel parameter alignment");
#endif
_Static_assert(offsetof(nvk_cudnn_longfft_causal_conv1d_params, batch) == 80,
               "FFT causal convolution kernel pointer offsets");
_Static_assert(offsetof(nvk_cudnn_longfft_causal_conv1d_params,
                         spectrum_stride_bins) == 108,
               "FFT causal convolution kernel scalar offsets");
_Static_assert(offsetof(nvk_cudnn_longfft_causal_conv1d_params,
                         product_spectrum) == 64,
               "FFT causal convolution product-spectrum pointer offset");
_Static_assert(offsetof(nvk_cudnn_longfft_causal_conv1d_params, dweight) == 72,
               "FFT causal convolution dweight pointer offset");
_Static_assert(sizeof(nvk_cudnn_longfft_causal_complex_f32) == 8,
               "cuFFT single-precision complex element layout");

#endif
