#ifndef NVK_CUDNN_CONV2D_BACKWARD_FFT_F32_ABI_H
#define NVK_CUDNN_CONV2D_BACKWARD_FFT_F32_ABI_H

#include <stddef.h>
#include <stdint.h>

#define NVK_CUDNN_CONV2D_BACKWARD_FFT_MODE_CROSS_CORRELATION 0u
#define NVK_CUDNN_CONV2D_BACKWARD_FFT_MODE_CONVOLUTION 1u
#define NVK_CUDNN_CONV2D_BACKWARD_FFT_ACCUMULATE 1u
#define NVK_CUDNN_CONV2D_BACKWARD_FFT_OVERWRITE 0u
#define NVK_CUDNN_CONV2D_BACKWARD_FFT_BLOCK_SIZE 128u

typedef struct nvk_cudnn_conv2d_backward_fft_complex_f32 {
  float x;
  float y;
} nvk_cudnn_conv2d_backward_fft_complex_f32;

/*
 * One launch describes one NCHW/NHWC-independent tensor plane. Tensor strides
 * are in float elements. tile_origin_h/w are absolute dY coordinates (oy0,
 * ox0); tile_dy_h/w are the active dY counts in this tile, at most 32 each.
 * FFT real buffers are contiguous [fft_h, fft_w]; R2C buffers are contiguous
 * [fft_h, spectrum_pitch], where the pitch is fft_w / 2 + 1 complex values.
 * The host binds the stream and cuFFT plans, and passes alpha pre-scaled by
 * (fft_h * fft_w). It applies beta to dX once before launching tiles.
 */
typedef struct nvk_cudnn_conv2d_backward_fft_params {
  uint64_t dy;
  uint64_t filter;
  uint64_t dx;
  uint64_t dy_tile;
  uint64_t filter_tile;
  uint64_t dy_spectrum;
  uint64_t filter_spectrum;
  uint64_t product_spectrum;
  uint64_t inverse_tile;

  uint64_t dy_stride_h;
  uint64_t dy_stride_w;
  uint64_t filter_stride_h;
  uint64_t filter_stride_w;
  uint64_t dx_stride_h;
  uint64_t dx_stride_w;

  uint64_t dx_h;
  uint64_t dx_w;
  uint64_t dy_h;
  uint64_t dy_w;
  uint64_t filter_h;
  uint64_t filter_w;
  uint64_t tile_dy_h;
  uint64_t tile_dy_w;
  uint64_t tile_origin_h;
  uint64_t tile_origin_w;
  uint64_t stride_h;
  uint64_t stride_w;
  uint64_t dilation_h;
  uint64_t dilation_w;
  uint64_t prepad_h;
  uint64_t prepad_w;
  uint64_t fft_h;
  uint64_t fft_w;
  uint64_t spectrum_pitch;

  uint32_t convolution_mode;
  uint32_t accumulate;
  float alpha;
  uint32_t reserved;
} nvk_cudnn_conv2d_backward_fft_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cudnn_conv2d_backward_fft_complex_f32) == 8,
              "2D backward FFT complex FP32 layout");
static_assert(sizeof(nvk_cudnn_conv2d_backward_fft_params) == 288,
              "2D backward FFT parameter ABI size");
static_assert(alignof(nvk_cudnn_conv2d_backward_fft_params) == 8,
              "2D backward FFT parameter ABI alignment");
static_assert(offsetof(nvk_cudnn_conv2d_backward_fft_params, dy_stride_h) ==
                  72,
              "2D backward FFT pointer field offsets");
static_assert(offsetof(nvk_cudnn_conv2d_backward_fft_params, dx_h) == 120,
              "2D backward FFT tensor field offsets");
static_assert(offsetof(nvk_cudnn_conv2d_backward_fft_params, fft_h) == 248,
              "2D backward FFT geometry field offsets");
static_assert(offsetof(nvk_cudnn_conv2d_backward_fft_params,
                        convolution_mode) == 272,
              "2D backward FFT mode field offset");
static_assert(offsetof(nvk_cudnn_conv2d_backward_fft_params, alpha) == 280,
              "2D backward FFT scalar field offset");
#else
_Static_assert(sizeof(nvk_cudnn_conv2d_backward_fft_complex_f32) == 8,
               "2D backward FFT complex FP32 layout");
_Static_assert(sizeof(nvk_cudnn_conv2d_backward_fft_params) == 288,
               "2D backward FFT parameter ABI size");
_Static_assert(_Alignof(nvk_cudnn_conv2d_backward_fft_params) == 8,
               "2D backward FFT parameter ABI alignment");
_Static_assert(offsetof(nvk_cudnn_conv2d_backward_fft_params, dy_stride_h) ==
                   72,
               "2D backward FFT pointer field offsets");
_Static_assert(offsetof(nvk_cudnn_conv2d_backward_fft_params, dx_h) == 120,
               "2D backward FFT tensor field offsets");
_Static_assert(offsetof(nvk_cudnn_conv2d_backward_fft_params, fft_h) == 248,
               "2D backward FFT geometry field offsets");
_Static_assert(offsetof(nvk_cudnn_conv2d_backward_fft_params,
                         convolution_mode) == 272,
               "2D backward FFT mode field offset");
_Static_assert(offsetof(nvk_cudnn_conv2d_backward_fft_params, alpha) == 280,
               "2D backward FFT scalar field offset");
#endif

#endif
