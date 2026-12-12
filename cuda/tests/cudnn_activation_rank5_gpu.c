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

static float activation_reference(cudnnActivationMode_t mode, float x,
                                  float parameter) {
  switch (mode) {
  case CUDNN_ACTIVATION_SIGMOID:
    return 1.0f / (1.0f + expf(-x));
  case CUDNN_ACTIVATION_TANH:
    return tanhf(x);
  case CUDNN_ACTIVATION_RELU:
    return x > 0.0f ? x : 0.0f;
  case CUDNN_ACTIVATION_CLIPPED_RELU:
    return x > 0.0f ? fminf(x, parameter) : 0.0f;
  case CUDNN_ACTIVATION_ELU:
    return x >= 0.0f ? x : parameter * expm1f(x);
  case CUDNN_ACTIVATION_SWISH:
    return x / (1.0f + expf(-parameter * x));
  default:
    return NAN;
  }
}

static float activation_backward_reference(cudnnActivationMode_t mode,
                                            float x, float y, float dy,
                                            float parameter) {
  switch (mode) {
  case CUDNN_ACTIVATION_SIGMOID:
    return y * (1.0f - y) * dy;
  case CUDNN_ACTIVATION_TANH:
    return (1.0f - y * y) * dy;
  case CUDNN_ACTIVATION_RELU:
    return x > 0.0f ? dy : 0.0f;
  case CUDNN_ACTIVATION_CLIPPED_RELU:
    return x > 0.0f && x < parameter ? dy : 0.0f;
  case CUDNN_ACTIVATION_ELU:
    return x >= 0.0f ? dy : parameter * expf(x) * dy;
  case CUDNN_ACTIVATION_SWISH: {
    const float z = parameter * x;
    const float sigmoid = 1.0f / (1.0f + expf(-z));
    return (sigmoid + z * sigmoid * (1.0f - sigmoid)) * dy;
  }
  default:
    return NAN;
  }
}

static int run_case(cudnnDataType_t type, const char *name,
                    cudnnActivationMode_t mode, float parameter,
                    const char *mode_name) {
  int result = 1;
  cudnnHandle_t handle = NULL;
  cudnnActivationDescriptor_t activation = NULL;
  cudnnTensorDescriptor_t x_desc = NULL, y_desc = NULL, dy_desc = NULL,
                         dx_desc = NULL;
  GuardedBuffer x = {0}, y = {0}, dy = {0}, dx = {0};
  const int dimensions[5] = {kN, kC, kD, kH, kW};
  const int strides[5] = {kC * kD * kH * kW, kD * kH * kW,
                          kH * kW, kW, 1};
  const float alpha = 1.0f, beta = 0.0f;
  const size_t bytes = (size_t)kElements * element_bytes(type);
  unsigned char host_x[sizeof(float) * kElements] = {0};
  unsigned char host_dy[sizeof(float) * kElements] = {0};
  float expected_y[kElements] = {0};
  float expected_dx[kElements] = {0};
  const float tolerance = type == CUDNN_DATA_FLOAT
                              ? 2.0e-4f
                              : type == CUDNN_DATA_HALF ? 0.01f : 0.05f;

  for (size_t i = 0; i < kElements; ++i) {
    const float value = (float)((int)(i % 7u) - 3) * 0.375f;
    const float upstream = (float)((int)(i % 5u) - 2) * 0.25f;
    store_value(host_x, type, i, value);
    store_value(host_dy, type, i, upstream);
    expected_y[i] = activation_reference(mode, value, parameter);
    expected_dx[i] = activation_backward_reference(
        mode, value, expected_y[i], upstream, parameter);
  }

#define REQUIRE_CUDA(call)                                                     \
  do {                                                                         \
    cudaError_t error_ = (call);                                               \
    if (error_ != cudaSuccess) {                                               \
      fprintf(stderr, "%s failed with CUDA status %d\n", #call,             \
              (int)error_);                                                    \
      goto cleanup;                                                            \
    }                                                                          \
  } while (0)
#define REQUIRE_CUDNN(call)                                                    \
  do {                                                                         \
    cudnnStatus_t status_ = (call);                                            \
    if (status_ != CUDNN_STATUS_SUCCESS) {                                     \
      fprintf(stderr, "%s failed with cuDNN status %d\n", #call,            \
              (int)status_);                                                   \
      goto cleanup;                                                            \
    }                                                                          \
  } while (0)

  REQUIRE_CUDNN(cudnnCreate(&handle));
  REQUIRE_CUDNN(cudnnCreateActivationDescriptor(&activation));
  REQUIRE_CUDNN(cudnnSetActivationDescriptor(
      activation, mode, CUDNN_NOT_PROPAGATE_NAN, parameter));
  if (mode == CUDNN_ACTIVATION_SWISH)
    REQUIRE_CUDNN(cudnnSetActivationDescriptorSwishBeta(
        activation, parameter));
  REQUIRE_CUDNN(cudnnCreateTensorDescriptor(&x_desc));
  REQUIRE_CUDNN(cudnnCreateTensorDescriptor(&y_desc));
  REQUIRE_CUDNN(cudnnCreateTensorDescriptor(&dy_desc));
  REQUIRE_CUDNN(cudnnCreateTensorDescriptor(&dx_desc));
  REQUIRE_CUDNN(cudnnSetTensorNdDescriptor(x_desc, type, 5, dimensions,
                                           strides));
  REQUIRE_CUDNN(cudnnSetTensorNdDescriptor(y_desc, type, 5, dimensions,
                                           strides));
  REQUIRE_CUDNN(cudnnSetTensorNdDescriptor(dy_desc, type, 5, dimensions,
                                           strides));
  REQUIRE_CUDNN(cudnnSetTensorNdDescriptor(dx_desc, type, 5, dimensions,
                                           strides));
  if (!allocate_guarded(&x, bytes) || !allocate_guarded(&y, bytes) ||
      !allocate_guarded(&dy, bytes) || !allocate_guarded(&dx, bytes)) {
    fprintf(stderr, "rank-5 activation guard allocation failed\n");
    goto cleanup;
  }
  REQUIRE_CUDA(cudaMemcpy(x.data, host_x, bytes, cudaMemcpyHostToDevice));
  REQUIRE_CUDA(cudaMemcpy(dy.data, host_dy, bytes, cudaMemcpyHostToDevice));
  REQUIRE_CUDNN(cudnnActivationForward(handle, activation, &alpha, x_desc,
                                       x.data, &beta, y_desc, y.data));
  REQUIRE_CUDA(cudaDeviceSynchronize());
  unsigned char *host_output = malloc(bytes);
  if (!host_output || cudaMemcpy(host_output, y.data, bytes,
                                 cudaMemcpyDeviceToHost) != cudaSuccess) {
    free(host_output);
    goto cleanup;
  }
  for (size_t i = 0; i < kElements; ++i) {
    if (fabsf(load_value(host_output, type, i) - expected_y[i]) > tolerance) {
      fprintf(stderr, "%s %s rank-5 activation forward differs at %zu\n",
              name, mode_name, i);
      free(host_output);
      goto cleanup;
    }
  }
  free(host_output);
  if (!guards_are_intact(&x) || !guards_are_intact(&y))
    goto cleanup;

  REQUIRE_CUDNN(cudnnActivationBackward(
      handle, activation, &alpha, y_desc, y.data, dy_desc, dy.data, x_desc,
      x.data, &beta, dx_desc, dx.data));
  REQUIRE_CUDA(cudaDeviceSynchronize());
  host_output = malloc(bytes);
  if (!host_output || cudaMemcpy(host_output, dx.data, bytes,
                                 cudaMemcpyDeviceToHost) != cudaSuccess) {
    free(host_output);
    goto cleanup;
  }
  for (size_t i = 0; i < kElements; ++i) {
    if (fabsf(load_value(host_output, type, i) - expected_dx[i]) > tolerance) {
      fprintf(stderr, "%s %s rank-5 activation backward differs at %zu\n",
              name, mode_name, i);
      free(host_output);
      goto cleanup;
    }
  }
  free(host_output);
  if (!guards_are_intact(&dy) || !guards_are_intact(&dx))
    goto cleanup;
  printf("PASS cuDNN %s rank-5 %s Activation forward/backward\n", name,
         mode_name);
  result = 0;

cleanup:
  if (handle)
    (void)cudnnDestroy(handle);
  if (activation)
    (void)cudnnDestroyActivationDescriptor(activation);
  if (x_desc)
    (void)cudnnDestroyTensorDescriptor(x_desc);
  if (y_desc)
    (void)cudnnDestroyTensorDescriptor(y_desc);
  if (dy_desc)
    (void)cudnnDestroyTensorDescriptor(dy_desc);
  if (dx_desc)
    (void)cudnnDestroyTensorDescriptor(dx_desc);
  release_guarded(&x);
  release_guarded(&y);
  release_guarded(&dy);
  release_guarded(&dx);
  return result;
}

int main(void) {
  const struct {
    cudnnActivationMode_t mode;
    float parameter;
    const char *name;
  } cases[] = {
      {CUDNN_ACTIVATION_SIGMOID, 0.0f, "Sigmoid"},
      {CUDNN_ACTIVATION_TANH, 0.0f, "Tanh"},
      {CUDNN_ACTIVATION_RELU, 0.0f, "ReLU"},
      {CUDNN_ACTIVATION_CLIPPED_RELU, 1.25f, "ClippedReLU"},
      {CUDNN_ACTIVATION_ELU, 1.5f, "ELU"},
      {CUDNN_ACTIVATION_SWISH, 1.0f, "Swish"},
  };
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
    if (run_case(CUDNN_DATA_FLOAT, "FP32", cases[i].mode,
                 cases[i].parameter, cases[i].name) ||
        run_case(CUDNN_DATA_HALF, "FP16", cases[i].mode,
                 cases[i].parameter, cases[i].name) ||
        run_case(CUDNN_DATA_BFLOAT16, "BF16", cases[i].mode,
                 cases[i].parameter, cases[i].name))
      return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
