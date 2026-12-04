#ifndef NVK_CUDNN_BATCHNORM_INFERENCE_MIXED_ORACLE_H
#define NVK_CUDNN_BATCHNORM_INFERENCE_MIXED_ORACLE_H

#include <cudnn.h>
#include "cudnn_test_float16.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>

static inline size_t cudnn_bn_inference_offset(const uint32_t strides[4],
                                              size_t n, size_t c,
                                              size_t h, size_t w) {
  return n * strides[0] + c * strides[1] + h * strides[2] + w * strides[3];
}

static inline float cudnn_bn_inference_load(const void *data, size_t index,
                                            cudnnDataType_t type) {
  if (type == CUDNN_DATA_FLOAT)
    return ((const float *)data)[index];
  return cudnn_test_decode16(type, ((const uint16_t *)data)[index]);
}

static inline void cudnn_bn_inference_store(void *data, size_t index,
                                           cudnnDataType_t type, float value) {
  if (type == CUDNN_DATA_FLOAT)
    ((float *)data)[index] = value;
  else
    ((uint16_t *)data)[index] = cudnn_test_encode16(type, value);
}

static inline void cudnn_bn_inference_reference(
    cudnnDataType_t storage_type, cudnnDataType_t parameter_type,
    size_t n_count, size_t c_count, size_t h_count, size_t w_count,
    int per_activation, const uint32_t x_stride[4],
    const uint32_t y_stride[4], const uint32_t parameter_stride[4],
    const void *x, void *y, const void *scale, const void *bias,
    const void *mean, const void *variance, float alpha, float beta,
    double epsilon) {
  for (size_t n = 0; n < n_count; ++n) {
    for (size_t c = 0; c < c_count; ++c) {
      for (size_t h = 0; h < h_count; ++h) {
        for (size_t w = 0; w < w_count; ++w) {
          const size_t xi = cudnn_bn_inference_offset(x_stride, n, c, h, w);
          const size_t yi = cudnn_bn_inference_offset(y_stride, n, c, h, w);
          const size_t pi = c * parameter_stride[1] +
              (per_activation ? h * parameter_stride[2] +
                                    w * parameter_stride[3]
                              : 0);
          const double input = cudnn_bn_inference_load(x, xi, storage_type);
          const double old_output = cudnn_bn_inference_load(y, yi, storage_type);
          const double gamma = cudnn_bn_inference_load(scale, pi, parameter_type);
          const double offset = cudnn_bn_inference_load(bias, pi, parameter_type);
          const double estimated_mean =
              cudnn_bn_inference_load(mean, pi, parameter_type);
          const double estimated_variance =
              cudnn_bn_inference_load(variance, pi, parameter_type);
          const double normalized = (input - estimated_mean) /
                                    sqrt(estimated_variance + epsilon);
          const double result = beta * old_output +
              alpha * (offset + gamma * normalized);
          cudnn_bn_inference_store(y, yi, storage_type, (float)result);
        }
      }
    }
  }
}

#endif
