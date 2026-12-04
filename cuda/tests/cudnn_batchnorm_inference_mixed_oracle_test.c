#include "cudnn_batchnorm_inference_mixed_oracle.h"

#include <stdio.h>

int main(void) {
  const uint32_t stride[4] = {2, 2, 2, 1};
  const uint32_t parameter_stride[4] = {1, 1, 1, 1};
  const float scale_f32[1] = {2.0f};
  const float bias_f32[1] = {-1.0f};
  const float mean_f32[1] = {0.5f};
  const float variance_f32[1] = {0.25f};
  const cudnnDataType_t types[2] = {CUDNN_DATA_HALF, CUDNN_DATA_BFLOAT16};

  for (size_t i = 0; i < 2; ++i) {
    const cudnnDataType_t type = types[i];
    const cudnnDataType_t parameter_type =
        type == CUDNN_DATA_HALF ? CUDNN_DATA_FLOAT : CUDNN_DATA_BFLOAT16;
    const float values[2] = {1.0f, 3.0f};
    uint16_t x[2], y[2];
    for (size_t j = 0; j < 2; ++j) {
      x[j] = cudnn_test_encode16(type, values[j]);
      y[j] = cudnn_test_encode16(type, -3.0f);
    }
    uint16_t scale16 = cudnn_test_encode16(parameter_type, 2.0f);
    uint16_t bias16 = cudnn_test_encode16(parameter_type, -1.0f);
    uint16_t mean16 = cudnn_test_encode16(parameter_type, 0.5f);
    uint16_t variance16 = cudnn_test_encode16(parameter_type, 0.25f);
    const void *scale = parameter_type == CUDNN_DATA_FLOAT
                            ? (const void *)scale_f32 : &scale16;
    const void *bias = parameter_type == CUDNN_DATA_FLOAT
                           ? (const void *)bias_f32 : &bias16;
    const void *mean = parameter_type == CUDNN_DATA_FLOAT
                           ? (const void *)mean_f32 : &mean16;
    const void *variance = parameter_type == CUDNN_DATA_FLOAT
                               ? (const void *)variance_f32 : &variance16;

    cudnn_bn_inference_reference(type, parameter_type, 1, 1, 1, 2, 0,
        stride, stride, parameter_stride, x, y, scale, bias, mean, variance,
        2.0f, 0.0f, 0.75);
    if (cudnn_test_decode16(type, y[0]) != 0.0f ||
        cudnn_test_decode16(type, y[1]) != 8.0f) {
      fprintf(stderr, "BatchNorm %s oracle mismatch: %.7g, %.7g\n",
              type == CUDNN_DATA_HALF ? "FP16" : "BF16",
              cudnn_test_decode16(type, y[0]),
              cudnn_test_decode16(type, y[1]));
      return 1;
    }
  }
  puts("PASS cuDNN mixed BatchNorm inference CPU oracle: FP16 and BF16");
  return 0;
}
