#ifndef NVK_CUDNN_FFT_CAUSAL_CONV1D_F32_ABI_H
#define NVK_CUDNN_FFT_CAUSAL_CONV1D_F32_ABI_H

#include <stddef.h>
#include <stdint.h>

#define NVK_CUDNN_FFT_CAUSAL_CONV1D_BLOCK_SIZE 128u

/* cuDNN 9.28.1 cudnnDataType_t ABI values used by this private kernel ABI. */
enum {
  NVK_FFT_CUDNN_DATA_FLOAT = 0,
  NVK_FFT_CUDNN_DATA_DOUBLE = 1,
  NVK_FFT_CUDNN_DATA_HALF = 2,
  NVK_FFT_CUDNN_DATA_BFLOAT16 = 9
};

typedef struct nvk_cudnn_fft_causal_complex_f32 {
  float x;
  float y;
} nvk_cudnn_fft_causal_complex_f32;

typedef struct nvk_cudnn_fft_causal_conv1d_params {
  uint64_t x;
  uint64_t weight;
  uint64_t y;
  uint64_t input_tiles;
  uint64_t input_spectrum;
  uint64_t filter_padded;
  uint64_t filter_spectrum;
  uint64_t convolution_tiles;
  uint32_t batch;
  uint32_t dim;
  uint32_t seq_len;
  uint32_t kernel_size;
  uint32_t tile_count;
  uint32_t fft_len;
  uint32_t channel;
  uint32_t data_type;
} nvk_cudnn_fft_causal_conv1d_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cudnn_fft_causal_conv1d_params) == 96,
              "FFT causal convolution kernel parameter ABI");
static_assert(alignof(nvk_cudnn_fft_causal_conv1d_params) == 8,
              "FFT causal convolution kernel parameter alignment");
#else
_Static_assert(sizeof(nvk_cudnn_fft_causal_conv1d_params) == 96,
               "FFT causal convolution kernel parameter ABI");
_Static_assert(_Alignof(nvk_cudnn_fft_causal_conv1d_params) == 8,
               "FFT causal convolution kernel parameter alignment");
#endif
_Static_assert(offsetof(nvk_cudnn_fft_causal_conv1d_params, batch) == 64,
               "FFT causal convolution kernel pointer offsets");
_Static_assert(offsetof(nvk_cudnn_fft_causal_conv1d_params, data_type) == 92,
               "FFT causal convolution kernel dtype offset");
_Static_assert(sizeof(nvk_cudnn_fft_causal_complex_f32) == 8,
               "cuFFT single-precision complex element layout");

#endif
