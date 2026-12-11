#include "im2col_f32_abi.h"
#include "../cublaslt/gemm_device_helpers.h"

#include <stdint.h>

template <typename Params>
static __attribute__((device, always_inline)) inline void
nvk_cudnn_im2col_storage(const Params params, uint32_t storage_type) {
  const uint32_t output_index =
      (uint32_t)blockIdx.x * (uint32_t)blockDim.x + (uint32_t)threadIdx.x;
  if (output_index >= params.output_elements)
    return;

  const uint32_t k_width = params.c * params.filter_h * params.filter_w;
  const uint32_t row = output_index / k_width;
  const uint32_t k = output_index % k_width;
  const uint32_t output_plane = params.out_h * params.out_w;
  const uint32_t n = row / output_plane;
  const uint32_t output_position = row % output_plane;
  const uint32_t output_h = output_position / params.out_w;
  const uint32_t output_w = output_position % params.out_w;

  const uint32_t filter_plane = params.filter_h * params.filter_w;
  const uint32_t c = k / filter_plane;
  const uint32_t filter_position = k % filter_plane;
  const uint32_t filter_h = filter_position / params.filter_w;
  const uint32_t filter_w = filter_position % params.filter_w;
  const uint32_t sample_h = params.mode
                                ? params.filter_h - 1u - filter_h
                                : filter_h;
  const uint32_t sample_w = params.mode
                                ? params.filter_w - 1u - filter_w
                                : filter_w;
  const int64_t input_h = (int64_t)output_h * params.stride_h - params.pad_h +
                          (int64_t)sample_h * params.dilation_h;
  const int64_t input_w = (int64_t)output_w * params.stride_w - params.pad_w +
                          (int64_t)sample_w * params.dilation_w;

  float value = 0.0f;
  if (input_h >= 0 && input_h < params.h && input_w >= 0 &&
      input_w < params.w) {
    const uint64_t source_offset =
        (uint64_t)n * params.x_strides[0] +
        (uint64_t)c * params.x_strides[1] +
        (uint64_t)input_h * params.x_strides[2] +
        (uint64_t)input_w * params.x_strides[3];
    value = nvk_gemm_load(params.x, source_offset, storage_type);
  }
  nvk_gemm_store(params.col, output_index, storage_type, value);
}

extern "C" __global__ void nvk_cudnn_im2col_f32_v1(
    const nvk_cudnn_im2col_f32_params params) {
  nvk_cudnn_im2col_storage(params, NVK_CUDNN_IM2COL_STORAGE_F32);
}

extern "C" __global__ void nvk_cudnn_im2col_f16_v1(
    const nvk_cudnn_im2col_storage_params params) {
  nvk_cudnn_im2col_storage(params, NVK_CUDNN_IM2COL_STORAGE_F16);
}

extern "C" __global__ void nvk_cudnn_im2col_bf16_v1(
    const nvk_cudnn_im2col_storage_params params) {
  nvk_cudnn_im2col_storage(params, NVK_CUDNN_IM2COL_STORAGE_BF16);
}
