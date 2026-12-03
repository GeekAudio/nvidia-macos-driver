#ifndef NVK_CUDNN_FFT_CAUSAL_CONV1D_BACKWARD_F32_ABI_H
#define NVK_CUDNN_FFT_CAUSAL_CONV1D_BACKWARD_F32_ABI_H

#include <stddef.h>
#include <stdint.h>

#define NVK_CUDNN_FFT_CAUSAL_BWD_BLOCK_SIZE 128u

typedef struct nvk_cudnn_fft_causal_complex_f32 {
  float x;
  float y;
} nvk_cudnn_fft_causal_complex_f32;

typedef struct nvk_cudnn_fft_causal_conv1d_backward_params {
  uint64_t x;
  uint64_t weight;
  uint64_t dy;
  uint64_t dx;
  uint64_t dweight;
  uint64_t fft_input;
  uint64_t fft_output;
  uint64_t spectrum_a;
  uint64_t spectrum_b;
  uint64_t filter_padded;
  uint64_t filter_spectrum;
  uint64_t dweight_partials;
  uint32_t batch;
  uint32_t dim;
  uint32_t seq_len;
  uint32_t kernel_size;
  uint32_t tile_count;
  uint32_t fft_len;
  uint32_t channel;
  uint32_t tile;
  uint32_t batch_index;
  uint32_t reserved;
} nvk_cudnn_fft_causal_conv1d_backward_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cudnn_fft_causal_conv1d_backward_params) == 136,
              "FFT causal convolution backward kernel parameter ABI");
static_assert(alignof(nvk_cudnn_fft_causal_conv1d_backward_params) == 8,
              "FFT causal convolution backward kernel parameter alignment");
#else
_Static_assert(sizeof(nvk_cudnn_fft_causal_conv1d_backward_params) == 136,
               "FFT causal convolution backward kernel parameter ABI");
_Static_assert(_Alignof(nvk_cudnn_fft_causal_conv1d_backward_params) == 8,
               "FFT causal convolution backward kernel parameter alignment");
#endif
_Static_assert(sizeof(nvk_cudnn_fft_causal_complex_f32) == 8,
               "cuFFT single-precision complex element layout");
_Static_assert(offsetof(nvk_cudnn_fft_causal_conv1d_backward_params, batch) ==
                   96,
               "FFT causal convolution backward pointer offsets");
_Static_assert(offsetof(nvk_cudnn_fft_causal_conv1d_backward_params,
                        batch_index) == 128,
               "FFT causal convolution backward scalar offsets");

#endif
