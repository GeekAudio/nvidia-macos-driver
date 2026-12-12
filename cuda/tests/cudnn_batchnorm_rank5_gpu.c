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

static int compare_data(const GuardedBuffer *buffer, cudnnDataType_t type,
                        const float expected[kElements], float tolerance,
                        const char *label) {
  unsigned char *host = malloc(buffer->bytes);
  if (!host)
    return 0;
  if (cudaMemcpy(host, buffer->data, buffer->bytes,
                 cudaMemcpyDeviceToHost) != cudaSuccess) {
    free(host);
    return 0;
  }
  int valid = 1;
  for (size_t i = 0; i < kElements; ++i) {
    const float actual = load_value(host, type, i);
    if (fabsf(actual - expected[i]) > tolerance) {
      fprintf(stderr, "%s differs at %zu: expected %.9g got %.9g\n", label,
              i, (double)expected[i], (double)actual);
      valid = 0;
      break;
    }
  }
  free(host);
  return valid;
}

static int run_case(cudnnDataType_t type, const char *name) {
  int result = 1;
  cudnnHandle_t handle = NULL;
  cudnnTensorDescriptor_t x_desc = NULL, y_desc = NULL, dy_desc = NULL,
                         dx_desc = NULL, parameter_desc = NULL;
  GuardedBuffer x = {0}, y = {0}, dy = {0}, dx = {0};
  float *scale = NULL, *bias = NULL, *saved_mean = NULL, *saved_inverse = NULL;
  float *dscale = NULL, *dbias = NULL;
  const float alpha_data = 1.0f, beta_data = 0.0f;
  const double epsilon = 1e-3;
  const int dimensions[5] = {kN, kC, kD, kH, kW};
  const int strides[5] = {kC * kD * kH * kW, kD * kH * kW,
                          kH * kW, kW, 1};
  const int parameter_dimensions[5] = {1, kC, 1, 1, 1};
  const int parameter_strides[5] = {kC, 1, 1, 1, 1};
  const size_t bytes = (size_t)kElements * element_bytes(type);
  unsigned char host_x[sizeof(float) * kElements] = {0};
  unsigned char host_dy[sizeof(float) * kElements] = {0};
  float expected_y[kElements] = {0};
  float expected_dx[kElements] = {0};
  double scale_gradient[kC] = {0};
  double bias_gradient[kC] = {0};
  const float channel_mean[kC] = {-0.5f, 0.25f};
  const float channel_scale[kC] = {2.0f, 3.0f};
  const float channel_bias[kC] = {0.5f, -0.25f};
  const double inverse = 1.0 / sqrt(1.0 + epsilon);
  const float tolerance = type == CUDNN_DATA_FLOAT
                              ? 1.0e-5f
                              : type == CUDNN_DATA_HALF ? 0.002f : 0.02f;

  for (size_t i = 0; i < kElements; ++i) {
    const size_t channel = (i / (kD * kH * kW)) % kC;
    const float centered = i % 2u == 0u ? -1.0f : 1.0f;
    const float value = channel_mean[channel] + centered;
    const float upstream = ((int)(i % 7u) - 3) * 0.25f;
    store_value(host_x, type, i, value);
    store_value(host_dy, type, i, upstream);
    const float normalized = (float)(centered * inverse);
    expected_y[i] = normalized * channel_scale[channel] + channel_bias[channel];
    scale_gradient[channel] += (double)upstream * normalized;
    bias_gradient[channel] += upstream;
  }
  for (size_t i = 0; i < kElements; ++i) {
    const size_t channel = (i / (kD * kH * kW)) % kC;
    const float centered = load_value(host_x, type, i) - channel_mean[channel];
    const float upstream = load_value(host_dy, type, i);
    const double normalized = centered * inverse;
    const double projected = upstream -
        (bias_gradient[channel] + normalized * scale_gradient[channel]) /
            (double)(kN * kD * kH * kW);
    expected_dx[i] = (float)(channel_scale[channel] * inverse * projected);
  }

#define REQUIRE_CUDA(call)                                                     \
  do {                                                                         \
    cudaError_t error_ = (call);                                               \
    if (error_ != cudaSuccess) {                                               \
      fail(#call, (int)error_);                                                \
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

  REQUIRE_CUDA(cudaMalloc((void **)&scale, kC * sizeof(float)));
  REQUIRE_CUDA(cudaMalloc((void **)&bias, kC * sizeof(float)));
  REQUIRE_CUDA(cudaMalloc((void **)&saved_mean, kC * sizeof(float)));
  REQUIRE_CUDA(cudaMalloc((void **)&saved_inverse, kC * sizeof(float)));
  REQUIRE_CUDA(cudaMalloc((void **)&dscale, kC * sizeof(float)));
  REQUIRE_CUDA(cudaMalloc((void **)&dbias, kC * sizeof(float)));
  REQUIRE_CUDA(cudaMemcpy(scale, channel_scale, kC * sizeof(float),
                          cudaMemcpyHostToDevice));
  REQUIRE_CUDA(cudaMemcpy(bias, channel_bias, kC * sizeof(float),
                          cudaMemcpyHostToDevice));
  REQUIRE_CUDA(cudaMemset(dscale, 0, kC * sizeof(float)));
  REQUIRE_CUDA(cudaMemset(dbias, 0, kC * sizeof(float)));
  if (!allocate_guarded(&x, bytes) || !allocate_guarded(&y, bytes) ||
      !allocate_guarded(&dy, bytes) || !allocate_guarded(&dx, bytes)) {
    fail("allocate rank-5 buffers", -1);
    goto cleanup;
  }
  REQUIRE_CUDA(cudaMemcpy(x.data, host_x, bytes, cudaMemcpyHostToDevice));
  REQUIRE_CUDA(cudaMemcpy(dy.data, host_dy, bytes, cudaMemcpyHostToDevice));

  REQUIRE_CUDNN(cudnnCreate(&handle));
  REQUIRE_CUDNN(cudnnCreateTensorDescriptor(&x_desc));
  REQUIRE_CUDNN(cudnnCreateTensorDescriptor(&y_desc));
  REQUIRE_CUDNN(cudnnCreateTensorDescriptor(&dy_desc));
  REQUIRE_CUDNN(cudnnCreateTensorDescriptor(&dx_desc));
  REQUIRE_CUDNN(cudnnCreateTensorDescriptor(&parameter_desc));
  REQUIRE_CUDNN(cudnnSetTensorNdDescriptor(x_desc, type, 5, dimensions,
                                           strides));
  REQUIRE_CUDNN(cudnnSetTensorNdDescriptor(y_desc, type, 5, dimensions,
                                           strides));
  REQUIRE_CUDNN(cudnnSetTensorNdDescriptor(dy_desc, type, 5, dimensions,
                                           strides));
  REQUIRE_CUDNN(cudnnSetTensorNdDescriptor(dx_desc, type, 5, dimensions,
                                           strides));
  REQUIRE_CUDNN(cudnnDeriveBNTensorDescriptor(
      parameter_desc, x_desc, CUDNN_BATCHNORM_SPATIAL));
  cudnnDataType_t derived_type;
  int derived_rank;
  int derived_dimensions[5] = {0};
  int derived_strides[5] = {0};
  REQUIRE_CUDNN(cudnnGetTensorNdDescriptor(
      parameter_desc, 5, &derived_type, &derived_rank, derived_dimensions,
      derived_strides));
  if (derived_type != (type == CUDNN_DATA_HALF ? CUDNN_DATA_FLOAT : type) ||
      derived_rank != 5 || memcmp(derived_dimensions, parameter_dimensions,
                                  sizeof(parameter_dimensions)) != 0) {
    fail("rank-5 derived BatchNorm descriptor", -1);
    goto cleanup;
  }
  if (type == CUDNN_DATA_BFLOAT16) {
    /* The current training kernel keeps the legacy FP32 affine-parameter ABI. */
    REQUIRE_CUDNN(cudnnSetTensorNdDescriptor(
        parameter_desc, CUDNN_DATA_FLOAT, 5, parameter_dimensions,
        parameter_strides));
  }

  REQUIRE_CUDNN(cudnnBatchNormalizationForwardTraining(
      handle, CUDNN_BATCHNORM_SPATIAL, &alpha_data, &beta_data, x_desc,
      x.data, y_desc, y.data, parameter_desc, scale, bias, 1.0, NULL, NULL,
      epsilon, saved_mean, saved_inverse));
  REQUIRE_CUDA(cudaDeviceSynchronize());
  REQUIRE_CUDA(cudaMemcpy((unsigned char *)x.data, host_x, bytes,
                          cudaMemcpyHostToDevice));
  if (!compare_data(&y, type, expected_y, tolerance, "rank-5 forward") ||
      !guards_are_intact(&y) || !guards_are_intact(&x)) {
    fail("rank-5 forward result", -1);
    goto cleanup;
  }

  REQUIRE_CUDNN(cudnnBatchNormalizationBackward(
      handle, CUDNN_BATCHNORM_SPATIAL, &alpha_data, &beta_data, &alpha_data,
      &beta_data, x_desc, x.data, dy_desc, dy.data, dx_desc, dx.data,
      parameter_desc, scale, dscale, dbias, epsilon, saved_mean,
      saved_inverse));
  REQUIRE_CUDA(cudaDeviceSynchronize());
  if (!compare_data(&dx, type, expected_dx, tolerance,
                    "rank-5 backward") ||
      !guards_are_intact(&dx) || !guards_are_intact(&dy)) {
    fail("rank-5 backward result", -1);
    goto cleanup;
  }
  float result_scale[kC] = {0}, result_bias[kC] = {0};
  REQUIRE_CUDA(cudaMemcpy(result_scale, dscale, sizeof(result_scale),
                          cudaMemcpyDeviceToHost));
  REQUIRE_CUDA(cudaMemcpy(result_bias, dbias, sizeof(result_bias),
                          cudaMemcpyDeviceToHost));
  for (size_t channel = 0; channel < kC; ++channel) {
    if (fabsf(result_scale[channel] - (float)scale_gradient[channel]) >
            2.0e-5f ||
        fabsf(result_bias[channel] - (float)bias_gradient[channel]) > 2.0e-5f) {
      fail("rank-5 parameter gradients", -1);
      goto cleanup;
    }
  }

  size_t workspace_size = 123, reserve_size = 123;
  REQUIRE_CUDNN(cudnnGetBatchNormalizationForwardTrainingExWorkspaceSize(
      handle, CUDNN_BATCHNORM_SPATIAL, CUDNN_BATCHNORM_OPS_BN, x_desc, NULL,
      y_desc, parameter_desc, NULL, &workspace_size));
  REQUIRE_CUDNN(cudnnGetBatchNormalizationTrainingExReserveSpaceSize(
      handle, CUDNN_BATCHNORM_SPATIAL, CUDNN_BATCHNORM_OPS_BN, NULL, x_desc,
      &reserve_size));
  if (workspace_size != 0 || reserve_size != 0) {
    fail("rank-5 BatchNorm Ex size queries", -1);
    goto cleanup;
  }
  REQUIRE_CUDNN(cudnnBatchNormalizationForwardTrainingEx(
      handle, CUDNN_BATCHNORM_SPATIAL, CUDNN_BATCHNORM_OPS_BN, &alpha_data,
      &beta_data, x_desc, x.data, NULL, NULL, y_desc, y.data, parameter_desc,
      scale, bias, 1.0, NULL, NULL, epsilon, saved_mean, saved_inverse, NULL,
      NULL, 0, NULL, 0));
  REQUIRE_CUDA(cudaDeviceSynchronize());
  if (!compare_data(&y, type, expected_y, tolerance, "rank-5 Ex forward") ||
      !guards_are_intact(&y)) {
    fail("rank-5 Ex forward result", -1);
    goto cleanup;
  }
  workspace_size = 123;
  REQUIRE_CUDNN(cudnnGetBatchNormalizationBackwardExWorkspaceSize(
      handle, CUDNN_BATCHNORM_SPATIAL, CUDNN_BATCHNORM_OPS_BN, x_desc, y_desc,
      dy_desc, NULL, dx_desc, parameter_desc, NULL, &workspace_size));
  if (workspace_size != 0) {
    fail("rank-5 BatchNorm Ex backward size query", -1);
    goto cleanup;
  }
  REQUIRE_CUDNN(cudnnBatchNormalizationBackwardEx(
      handle, CUDNN_BATCHNORM_SPATIAL, CUDNN_BATCHNORM_OPS_BN, &alpha_data,
      &beta_data, &alpha_data, &beta_data, x_desc, x.data, y_desc, y.data,
      dy_desc, dy.data, NULL, NULL, dx_desc, dx.data, parameter_desc, scale,
      bias, dscale, dbias, epsilon, saved_mean, saved_inverse, NULL, NULL, 0,
      NULL, 0));
  REQUIRE_CUDA(cudaDeviceSynchronize());
  if (!compare_data(&dx, type, expected_dx, tolerance, "rank-5 Ex backward") ||
      !guards_are_intact(&dx) || !guards_are_intact(&dy)) {
    fail("rank-5 Ex backward result", -1);
    goto cleanup;
  }
  printf("PASS cuDNN %s rank-5 BatchNorm forward/backward and Ex\n", name);
  result = 0;

cleanup:
  if (handle)
    (void)cudnnDestroy(handle);
  if (x_desc)
    (void)cudnnDestroyTensorDescriptor(x_desc);
  if (y_desc)
    (void)cudnnDestroyTensorDescriptor(y_desc);
  if (dy_desc)
    (void)cudnnDestroyTensorDescriptor(dy_desc);
  if (dx_desc)
    (void)cudnnDestroyTensorDescriptor(dx_desc);
  if (parameter_desc)
    (void)cudnnDestroyTensorDescriptor(parameter_desc);
  release_guarded(&x);
  release_guarded(&y);
  release_guarded(&dy);
  release_guarded(&dx);
  if (scale)
    (void)cudaFree(scale);
  if (bias)
    (void)cudaFree(bias);
  if (saved_mean)
    (void)cudaFree(saved_mean);
  if (saved_inverse)
    (void)cudaFree(saved_inverse);
  if (dscale)
    (void)cudaFree(dscale);
  if (dbias)
    (void)cudaFree(dbias);
  return result;
#undef REQUIRE_CUDA
#undef REQUIRE_CUDNN
}

int main(void) {
  if (run_case(CUDNN_DATA_FLOAT, "FP32"))
    return EXIT_FAILURE;
  if (run_case(CUDNN_DATA_HALF, "FP16"))
    return EXIT_FAILURE;
  return run_case(CUDNN_DATA_BFLOAT16, "BF16") ? EXIT_FAILURE : EXIT_SUCCESS;
}
