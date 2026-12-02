#include "batchnorm_inference_f32_abi.h"

static __attribute__((device, always_inline)) inline uint64_t
offset(const uint32_t stride[4], uint64_t n, uint64_t c, uint64_t h, uint64_t w) {
  return n * stride[0] + c * stride[1] + h * stride[2] + w * stride[3];
}

extern "C" __global__ void
nvk_cudnn_batchnorm_inference_f32(nvk_cudnn_bn_inference_params p) {
  uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t w = i % p.dimensions[3];
  i /= p.dimensions[3];
  const uint64_t h = i % p.dimensions[2];
  i /= p.dimensions[2];
  const uint64_t c = i % p.dimensions[1];
  const uint64_t n = i / p.dimensions[1];
  if (n >= p.dimensions[0])
    return;

  const uint64_t k = offset(p.parameter_stride, 0, c, h, w);
  const float value = ((const float *)p.x)[offset(p.x_stride, n, c, h, w)];
  const float delta = value - ((const float *)p.mean)[k];
  const float variance = ((const float *)p.variance)[k] + p.epsilon;
  float stddev;
  asm("sqrt.rn.f32 %0, %1;" : "=f"(stddev) : "f"(variance));
  const float normalized = delta / stddev;
  const float transformed = normalized * ((const float *)p.scale)[k] + ((const float *)p.bias)[k];
  float *dst = (float *)p.y + offset(p.y_stride, n, c, h, w);
  const float prior = p.beta == 0.0f ? 0.0f : p.beta * *dst;
  *dst = p.alpha * transformed + prior;
}
