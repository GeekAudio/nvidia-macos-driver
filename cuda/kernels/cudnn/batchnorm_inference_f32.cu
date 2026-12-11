#include "batchnorm_inference_f32_abi.h"
#include "batchnorm_inference_rank5_abi.h"
#include "../cublaslt/gemm_device_helpers.h"

#include <stdint.h>

NVK_DEVICE_INLINE uint64_t
nvk_cudnn_bn_inference_offset(const uint32_t stride[4], uint64_t n,
                             uint64_t c, uint64_t h, uint64_t w)
{
  return n * stride[0] + c * stride[1] + h * stride[2] + w * stride[3];
}

NVK_DEVICE_INLINE void
nvk_cudnn_bn_inference_execute(nvk_cudnn_bn_inference_params p,
                               uint32_t storage_type)
{
  const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t count = (uint64_t)p.dimensions[0] * p.dimensions[1] *
                         p.dimensions[2] * p.dimensions[3];
  if (i >= count)
    return;

  const uint64_t w = i % p.dimensions[3];
  uint64_t remaining = i / p.dimensions[3];
  const uint64_t h = remaining % p.dimensions[2];
  remaining /= p.dimensions[2];
  const uint64_t c = remaining % p.dimensions[1];
  const uint64_t n = remaining / p.dimensions[1];
  const uint64_t x_index =
      nvk_cudnn_bn_inference_offset(p.x_stride, n, c, h, w);
  const uint64_t y_index =
      nvk_cudnn_bn_inference_offset(p.y_stride, n, c, h, w);
  const uint64_t parameter_index =
      nvk_cudnn_bn_inference_offset(p.parameter_stride, 0, c, h, w);
  const uint32_t parameter_type = storage_type == NVK_GEMM_TYPE_BF16
                                      ? NVK_GEMM_TYPE_BF16
                                      : NVK_GEMM_TYPE_F32;

  const float value = nvk_gemm_load(p.x, x_index, storage_type);
  const float mean = nvk_gemm_load(p.mean, parameter_index, parameter_type);
  const float variance =
      nvk_gemm_load(p.variance, parameter_index, parameter_type);
  const float scale = nvk_gemm_load(p.scale, parameter_index, parameter_type);
  const float bias = nvk_gemm_load(p.bias, parameter_index, parameter_type);
  float stddev;
  asm volatile("sqrt.rn.f32 %0, %1;" : "=f"(stddev)
               : "f"(variance + p.epsilon));
  const float normalized = (value - mean) / stddev;
  const float transformed = normalized * scale + bias;
  const float prior = p.beta == 0.0f
                          ? 0.0f
                          : p.beta * nvk_gemm_load(p.y, y_index, storage_type);
  nvk_gemm_store(p.y, y_index, storage_type,
                 p.alpha * transformed + prior);
}

extern "C" __global__ void
nvk_cudnn_batchnorm_inference_f32(nvk_cudnn_bn_inference_params p)
{
  nvk_cudnn_bn_inference_execute(p, NVK_GEMM_TYPE_F32);
}

extern "C" __global__ void
nvk_cudnn_batchnorm_inference_f16_v1(nvk_cudnn_bn_inference_params p)
{
  nvk_cudnn_bn_inference_execute(p, NVK_GEMM_TYPE_F16);
}

extern "C" __global__ void
nvk_cudnn_batchnorm_inference_bf16_v1(nvk_cudnn_bn_inference_params p)
{
  nvk_cudnn_bn_inference_execute(p, NVK_GEMM_TYPE_BF16);
}

NVK_DEVICE_INLINE uint64_t
nvk_cudnn_bn_inference_rank5_offset(const uint32_t stride[5], uint64_t n,
                                    uint64_t c, uint64_t d, uint64_t h,
                                    uint64_t w)
{
  return n * stride[0] + c * stride[1] + d * stride[2] +
         h * stride[3] + w * stride[4];
}

NVK_DEVICE_INLINE void
nvk_cudnn_bn_inference_rank5_execute(
    nvk_cudnn_bn_inference_rank5_params p, uint32_t storage_type)
{
  const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t count = (uint64_t)p.dimensions[0] * p.dimensions[1] *
                         p.dimensions[2] * p.dimensions[3] * p.dimensions[4];
  if (i >= count)
    return;

  const uint64_t w = i % p.dimensions[4];
  uint64_t remaining = i / p.dimensions[4];
  const uint64_t h = remaining % p.dimensions[3];
  remaining /= p.dimensions[3];
  const uint64_t d = remaining % p.dimensions[2];
  remaining /= p.dimensions[2];
  const uint64_t c = remaining % p.dimensions[1];
  const uint64_t n = remaining / p.dimensions[1];
  const uint64_t x_index = nvk_cudnn_bn_inference_rank5_offset(
      p.x_stride, n, c, d, h, w);
  const uint64_t y_index = nvk_cudnn_bn_inference_rank5_offset(
      p.y_stride, n, c, d, h, w);
  const uint64_t parameter_index = nvk_cudnn_bn_inference_rank5_offset(
      p.parameter_stride, 0, c, d, h, w);
  const uint32_t parameter_type = storage_type == NVK_GEMM_TYPE_BF16
                                      ? NVK_GEMM_TYPE_BF16
                                      : NVK_GEMM_TYPE_F32;

  const float value = nvk_gemm_load(p.x, x_index, storage_type);
  const float mean = nvk_gemm_load(p.mean, parameter_index, parameter_type);
  const float variance =
      nvk_gemm_load(p.variance, parameter_index, parameter_type);
  const float scale = nvk_gemm_load(p.scale, parameter_index, parameter_type);
  const float bias = nvk_gemm_load(p.bias, parameter_index, parameter_type);
  float stddev;
  asm volatile("sqrt.rn.f32 %0, %1;" : "=f"(stddev)
               : "f"(variance + p.epsilon));
  const float normalized = (value - mean) / stddev;
  const float transformed = normalized * scale + bias;
  const float prior = p.beta == 0.0f
                          ? 0.0f
                          : p.beta * nvk_gemm_load(p.y, y_index, storage_type);
  nvk_gemm_store(p.y, y_index, storage_type,
                 p.alpha * transformed + prior);
}

extern "C" __global__ void
nvk_cudnn_batchnorm_inference_f32_v2(nvk_cudnn_bn_inference_rank5_params p)
{
  nvk_cudnn_bn_inference_rank5_execute(p, NVK_GEMM_TYPE_F32);
}

extern "C" __global__ void
nvk_cudnn_batchnorm_inference_f16_v2(nvk_cudnn_bn_inference_rank5_params p)
{
  nvk_cudnn_bn_inference_rank5_execute(p, NVK_GEMM_TYPE_F16);
}

extern "C" __global__ void
nvk_cudnn_batchnorm_inference_bf16_v2(nvk_cudnn_bn_inference_rank5_params p)
{
  nvk_cudnn_bn_inference_rank5_execute(p, NVK_GEMM_TYPE_BF16);
}
