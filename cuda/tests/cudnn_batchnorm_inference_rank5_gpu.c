#include <cuda_runtime_api.h>
#include <cudnn.h>

#include "cudnn_test_float16.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
  kN = 1,
  kC = 2,
  kD = 2,
  kH = 2,
  kW = 2,
  kElements = kN * kC * kD * kH * kW,
  kGuardBytes = 16
};

typedef struct {
  unsigned char *base;
  unsigned char *data;
  size_t bytes;
} GuardedBuffer;

static int fail(const char *operation, int status) {
  fprintf(stderr, "%s failed with status %d\n", operation, status);
  return 1;
}

static size_t element_bytes(cudnnDataType_t type) {
  return type == CUDNN_DATA_FLOAT ? sizeof(float) : sizeof(uint16_t);
}

static void store_value(void *buffer, cudnnDataType_t type, size_t index,
                        float value) {
  if (type == CUDNN_DATA_FLOAT)
    ((float *)buffer)[index] = value;
  else
    ((uint16_t *)buffer)[index] = cudnn_test_encode16(type, value);
}

static float load_value(const void *buffer, cudnnDataType_t type,
                        size_t index) {
  if (type == CUDNN_DATA_FLOAT)
    return ((const float *)buffer)[index];
  return cudnn_test_decode16(type, ((const uint16_t *)buffer)[index]);
}

static int allocate_guarded(GuardedBuffer *buffer, size_t bytes) {
  buffer->base = NULL;
  buffer->data = NULL;
  buffer->bytes = bytes;
  if (cudaMalloc((void **)&buffer->base, bytes + 2u * kGuardBytes) !=
      cudaSuccess)
    return 0;
  buffer->data = buffer->base + kGuardBytes;
  return cudaMemset(buffer->base, 0xa5, bytes + 2u * kGuardBytes) ==
         cudaSuccess;
}

static void release_guarded(GuardedBuffer *buffer) {
  if (buffer->base)
    (void)cudaFree(buffer->base);
  memset(buffer, 0, sizeof(*buffer));
}

static int guards_are_intact(const GuardedBuffer *buffer) {
  unsigned char *host = malloc(buffer->bytes + 2u * kGuardBytes);
  if (!host)
    return 0;
  int valid = cudaMemcpy(host, buffer->base,
                         buffer->bytes + 2u * kGuardBytes,
                         cudaMemcpyDeviceToHost) == cudaSuccess;
  for (size_t i = 0; valid && i < kGuardBytes; ++i)
    valid = host[i] == 0xa5 &&
            host[kGuardBytes + buffer->bytes + i] == 0xa5;
  free(host);
  return valid;
}

static int run_case(cudnnDataType_t type, const char *name) {
  int result = 1;
  cudnnHandle_t handle = NULL;
  cudnnTensorDescriptor_t x_desc = NULL, y_desc = NULL, parameter_desc = NULL;
  GuardedBuffer x = {0}, y = {0};
  void *scale = NULL, *bias = NULL, *mean = NULL, *variance = NULL;
  const int dimensions[5] = {kN, kC, kD, kH, kW};
  const int strides[5] = {kC * kD * kH * kW, kD * kH * kW,
                          kH * kW, kW, 1};
  const float alpha = 1.0f, beta = 0.0f;
  const double epsilon = 1e-3;
  const float channel_scale[kC] = {2.0f, 3.0f};
  const float channel_bias[kC] = {0.5f, -0.25f};
  const float channel_mean[kC] = {-0.5f, 0.25f};
  const float channel_variance[kC] = {1.0f, 1.5f};
  const size_t data_bytes = (size_t)kElements * element_bytes(type);
  unsigned char host_x[sizeof(float) * kElements] = {0};
  float expected[kElements] = {0};
  const float tolerance = type == CUDNN_DATA_FLOAT
                              ? 1.0e-5f
                              : type == CUDNN_DATA_HALF ? 0.003f : 0.025f;

  for (size_t i = 0; i < kElements; ++i) {
    const size_t channel = (i / (kD * kH * kW)) % kC;
    const float value = (float)((int)(i % 5u) - 2) * 0.375f +
                        channel_mean[channel];
    store_value(host_x, type, i, value);
    const float normalized =
        (value - channel_mean[channel]) /
        sqrtf(channel_variance[channel] + (float)epsilon);
    expected[i] = normalized * channel_scale[channel] + channel_bias[channel];
  }

#define REQUIRE_CUDA(call)                                                     \
  do {                                                                         \
    cudaError_t error_ = (call);                                               \
    if (error_ != cudaSuccess) {                                               \
      fail(#call, (int)error_);                                                 \
      goto cleanup;                                                            \
    }                                                                          \
  } while (0)
#define REQUIRE_CUDNN(call)                                                    \
  do {                                                                         \
    cudnnStatus_t status_ = (call);                                            \
    if (status_ != CUDNN_STATUS_SUCCESS) {                                     \
      fail(#call, (int)status_);                                               \
      goto cleanup;                                                            \
    }                                                                          \
  } while (0)

  REQUIRE_CUDNN(cudnnCreate(&handle));
  REQUIRE_CUDNN(cudnnCreateTensorDescriptor(&x_desc));
  REQUIRE_CUDNN(cudnnCreateTensorDescriptor(&y_desc));
  REQUIRE_CUDNN(cudnnCreateTensorDescriptor(&parameter_desc));
  REQUIRE_CUDNN(cudnnSetTensorNdDescriptor(x_desc, type, 5, dimensions,
                                           strides));
  REQUIRE_CUDNN(cudnnSetTensorNdDescriptor(y_desc, type, 5, dimensions,
                                           strides));
  REQUIRE_CUDNN(cudnnDeriveBNTensorDescriptor(
      parameter_desc, x_desc, CUDNN_BATCHNORM_SPATIAL));
  cudnnDataType_t parameter_type;
  int parameter_rank;
  int parameter_dimensions[5] = {0};
  int parameter_strides[5] = {0};
  REQUIRE_CUDNN(cudnnGetTensorNdDescriptor(
      parameter_desc, 5, &parameter_type, &parameter_rank,
      parameter_dimensions, parameter_strides));
  if (parameter_rank != 5 || parameter_dimensions[0] != 1 ||
      parameter_dimensions[1] != kC || parameter_dimensions[2] != 1 ||
      parameter_dimensions[3] != 1 || parameter_dimensions[4] != 1 ||
      parameter_type != (type == CUDNN_DATA_HALF ? CUDNN_DATA_FLOAT : type)) {
    fail("rank-5 inference descriptor", -1);
    goto cleanup;
  }
  const size_t parameter_bytes = (size_t)kC * element_bytes(parameter_type);
  unsigned char host_scale[sizeof(float) * kC] = {0};
  unsigned char host_bias[sizeof(float) * kC] = {0};
  unsigned char host_mean[sizeof(float) * kC] = {0};
  unsigned char host_variance[sizeof(float) * kC] = {0};
  for (size_t channel = 0; channel < kC; ++channel) {
    store_value(host_scale, parameter_type, channel, channel_scale[channel]);
    store_value(host_bias, parameter_type, channel, channel_bias[channel]);
    store_value(host_mean, parameter_type, channel, channel_mean[channel]);
    store_value(host_variance, parameter_type, channel,
                channel_variance[channel]);
  }
  REQUIRE_CUDA(cudaMalloc(&scale, parameter_bytes));
  REQUIRE_CUDA(cudaMalloc(&bias, parameter_bytes));
  REQUIRE_CUDA(cudaMalloc(&mean, parameter_bytes));
  REQUIRE_CUDA(cudaMalloc(&variance, parameter_bytes));
  REQUIRE_CUDA(cudaMemcpy(scale, host_scale, parameter_bytes,
                          cudaMemcpyHostToDevice));
  REQUIRE_CUDA(cudaMemcpy(bias, host_bias, parameter_bytes,
                          cudaMemcpyHostToDevice));
  REQUIRE_CUDA(cudaMemcpy(mean, host_mean, parameter_bytes,
                          cudaMemcpyHostToDevice));
  REQUIRE_CUDA(cudaMemcpy(variance, host_variance, parameter_bytes,
                          cudaMemcpyHostToDevice));
  if (!allocate_guarded(&x, data_bytes) || !allocate_guarded(&y, data_bytes)) {
    fail("allocate rank-5 inference buffers", -1);
    goto cleanup;
  }
  REQUIRE_CUDA(cudaMemcpy(x.data, host_x, data_bytes, cudaMemcpyHostToDevice));
  REQUIRE_CUDNN(cudnnBatchNormalizationForwardInference(
      handle, CUDNN_BATCHNORM_SPATIAL, &alpha, &beta, x_desc, x.data, y_desc,
      y.data, parameter_desc, scale, bias, mean, variance, epsilon));
  REQUIRE_CUDA(cudaDeviceSynchronize());
  unsigned char *host_y = malloc(data_bytes);
  if (!host_y || cudaMemcpy(host_y, y.data, data_bytes,
                            cudaMemcpyDeviceToHost) != cudaSuccess) {
    free(host_y);
    fail("copy rank-5 inference output", -1);
    goto cleanup;
  }
  for (size_t i = 0; i < kElements; ++i) {
    const float actual = load_value(host_y, type, i);
    if (fabsf(actual - expected[i]) > tolerance) {
      fprintf(stderr, "%s differs at %zu: expected %.9g got %.9g\n", name,
              i, (double)expected[i], (double)actual);
      free(host_y);
      goto cleanup;
    }
  }
  free(host_y);
  if (!guards_are_intact(&x) || !guards_are_intact(&y)) {
    fail("rank-5 inference guard", -1);
    goto cleanup;
  }
  printf("PASS cuDNN %s rank-5 BatchNorm inference\n", name);
  result = 0;

cleanup:
  if (handle)
    (void)cudnnDestroy(handle);
  if (x_desc)
    (void)cudnnDestroyTensorDescriptor(x_desc);
  if (y_desc)
    (void)cudnnDestroyTensorDescriptor(y_desc);
  if (parameter_desc)
    (void)cudnnDestroyTensorDescriptor(parameter_desc);
  release_guarded(&x);
  release_guarded(&y);
  if (scale)
    (void)cudaFree(scale);
  if (bias)
    (void)cudaFree(bias);
  if (mean)
    (void)cudaFree(mean);
  if (variance)
    (void)cudaFree(variance);
  return result;
}

int main(void) {
  if (run_case(CUDNN_DATA_FLOAT, "FP32") ||
      run_case(CUDNN_DATA_HALF, "FP16") ||
      run_case(CUDNN_DATA_BFLOAT16, "BF16"))
    return 1;
  return 0;
}
