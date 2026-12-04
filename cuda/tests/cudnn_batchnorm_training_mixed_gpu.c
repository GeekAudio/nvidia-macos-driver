#include <cudnn.h>
#include <cuda_runtime_api.h>

#include "cudnn_test_float16.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define N 2
#define C 2
#define H 2
#define W 3
#define ELEMENTS ((size_t)N * C * H * W)
#define PER_CHANNEL ((size_t)N * H * W)
#define DATA_BYTES (ELEMENTS * sizeof(uint16_t))
#define GUARD_BYTES 2

typedef struct {
  unsigned char *base;
  void *data;
  size_t bytes;
} guarded_allocation;

static int fail(const char *operation, int status) {
  fprintf(stderr, "%s failed with status %d\n", operation, status);
  return 1;
}

static int allocate_guarded(guarded_allocation *allocation, size_t bytes) {
  allocation->base = NULL;
  allocation->data = NULL;
  allocation->bytes = bytes;
  if (cudaMalloc((void **)&allocation->base, bytes + 2 * GUARD_BYTES) != cudaSuccess)
    return 1;
  allocation->data = allocation->base + GUARD_BYTES;
  return cudaMemset(allocation->base, 0xa5,
                    bytes + 2 * GUARD_BYTES) != cudaSuccess;
}

static int guards_are_intact(const guarded_allocation *allocation) {
  unsigned char *host = malloc(allocation->bytes + 2 * GUARD_BYTES);
  if (!host)
    return 0;
  int valid = cudaMemcpy(host, allocation->base,
                         allocation->bytes + 2 * GUARD_BYTES,
                         cudaMemcpyDeviceToHost) == cudaSuccess;
  for (size_t i = 0; valid && i < GUARD_BYTES; ++i) {
    valid = host[i] == 0xa5 &&
            host[GUARD_BYTES + allocation->bytes + i] == 0xa5;
  }
  free(host);
  return valid;
}

static int check_data_pattern(const guarded_allocation *allocation,
                              const uint16_t expected[ELEMENTS]) {
  uint16_t values[ELEMENTS];
  if (cudaMemcpy(values, allocation->data, allocation->bytes,
                 cudaMemcpyDeviceToHost) != cudaSuccess)
    return 0;
  for (size_t i = 0; i < ELEMENTS; ++i) {
    if (values[i] != expected[i]) {
      fprintf(stderr, "element %zu was 0x%04x, expected 0x%04x\n",
              i, values[i], expected[i]);
      return 0;
    }
  }
  return 1;
}

static int run_case(cudnnDataType_t data_type, const char *name) {
  int result = 1;
  cudnnHandle_t handle = NULL;
  cudnnTensorDescriptor_t x_desc = NULL, y_desc = NULL, dy_desc = NULL;
  cudnnTensorDescriptor_t dx_desc = NULL, parameter_desc = NULL;
  cudnnTensorDescriptor_t mismatched_desc = NULL;
  guarded_allocation x = {0}, y = {0}, dy = {0}, dx = {0};
  float *scale = NULL, *bias = NULL, *running_mean = NULL, *running_var = NULL;
  float *saved_mean = NULL, *saved_inverse = NULL;
  float *dscale = NULL, *dbias = NULL;
  float one = 1.0f, zero = 0.0f;
  const double epsilon = 1e-3;
  const double average_factor = 0.25;
  size_t workspace_size = 0, reserve_size = 0;
  float host_scale[C] = {2.0f, 3.0f};
  float host_bias[C] = {0.5f, -0.25f};
  float host_mean[C] = {0.25f, -0.5f};
  float host_variance[C] = {1.0f, 1.0f};
  float host_zero[C] = {0.0f, 0.0f};
  const float batch_mean[C] = {-0.5f, 0.25f};
  double inverse = 1.0 / sqrt(1.0 + epsilon);
  double expected_scale_gradient[C] = {0}, expected_bias_gradient[C] = {0};
  uint16_t input[ELEMENTS], upstream[ELEMENTS], expected_y[ELEMENTS];
  uint16_t expected_dx[ELEMENTS];
  /* Each channel has an even split at one above or below the mean. The
   * population variance is exactly one. Nonuniform upstream gradients
   * exercise all three terms of the backward projection. */
  for (size_t i = 0; i < ELEMENTS; ++i) {
    const size_t channel = (i / (H * W)) % C;
    const float centered = i % 2 == 0 ? -1.0f : 1.0f;
    float grad = ((int)(i % 7) - 3) * 0.25f;
    input[i] = cudnn_test_encode16(data_type, batch_mean[channel] + centered);
    upstream[i] = cudnn_test_encode16(data_type, grad);
    const double normalized = centered * inverse;
    expected_y[i] = cudnn_test_encode16(
        data_type, (float)(normalized * host_scale[channel] + host_bias[channel]));
    expected_scale_gradient[channel] += grad * normalized;
    expected_bias_gradient[channel] += grad;
  }
  for (size_t i = 0; i < ELEMENTS; ++i) {
    const size_t channel = (i / (H * W)) % C;
    double centered = cudnn_test_decode16(data_type, input[i]) - batch_mean[channel];
    double projected = cudnn_test_decode16(data_type, upstream[i]) -
        (expected_bias_gradient[channel] +
         centered * inverse * expected_scale_gradient[channel]) / PER_CHANNEL;
    expected_dx[i] = cudnn_test_encode16(
        data_type, (float)(host_scale[channel] * inverse * projected));
  }

#define REQUIRE_CUDA(call) do { \
  cudaError_t error = (call); \
  if (error != cudaSuccess) { \
    fail(#call, (int)error); \
    goto cleanup; \
  } \
} while (0)
#define REQUIRE_CUDNN(call) do { \
  cudnnStatus_t status = (call); \
  if (status != CUDNN_STATUS_SUCCESS) { \
    fail(#call, (int)status); \
    goto cleanup; \
  } \
} while (0)

  REQUIRE_CUDA(cudaMalloc((void **)&scale, C * sizeof(float)));
  REQUIRE_CUDA(cudaMalloc((void **)&bias, C * sizeof(float)));
  REQUIRE_CUDA(cudaMalloc((void **)&running_mean, C * sizeof(float)));
  REQUIRE_CUDA(cudaMalloc((void **)&running_var, C * sizeof(float)));
  REQUIRE_CUDA(cudaMalloc((void **)&saved_mean, C * sizeof(float)));
  REQUIRE_CUDA(cudaMalloc((void **)&saved_inverse, C * sizeof(float)));
  REQUIRE_CUDA(cudaMalloc((void **)&dscale, C * sizeof(float)));
  REQUIRE_CUDA(cudaMalloc((void **)&dbias, C * sizeof(float)));
  if (allocate_guarded(&x, DATA_BYTES) || allocate_guarded(&y, DATA_BYTES) ||
      allocate_guarded(&dy, DATA_BYTES) || allocate_guarded(&dx, DATA_BYTES)) {
    fail("allocate guarded 16-bit buffers", -1);
    goto cleanup;
  }

  REQUIRE_CUDA(cudaMemcpy(x.data, input, sizeof(input), cudaMemcpyHostToDevice));
  REQUIRE_CUDA(cudaMemcpy(dy.data, upstream, sizeof(upstream), cudaMemcpyHostToDevice));
  REQUIRE_CUDA(cudaMemcpy(scale, host_scale, sizeof(host_scale), cudaMemcpyHostToDevice));
  REQUIRE_CUDA(cudaMemcpy(bias, host_bias, sizeof(host_bias), cudaMemcpyHostToDevice));
  REQUIRE_CUDA(cudaMemcpy(running_mean, host_mean, sizeof(host_mean), cudaMemcpyHostToDevice));
  REQUIRE_CUDA(cudaMemcpy(running_var, host_variance, sizeof(host_variance), cudaMemcpyHostToDevice));
  REQUIRE_CUDA(cudaMemcpy(dscale, host_zero, sizeof(host_zero), cudaMemcpyHostToDevice));
  REQUIRE_CUDA(cudaMemcpy(dbias, host_zero, sizeof(host_zero), cudaMemcpyHostToDevice));

  REQUIRE_CUDNN(cudnnCreate(&handle));
  REQUIRE_CUDNN(cudnnCreateTensorDescriptor(&x_desc));
  REQUIRE_CUDNN(cudnnCreateTensorDescriptor(&y_desc));
  REQUIRE_CUDNN(cudnnCreateTensorDescriptor(&dy_desc));
  REQUIRE_CUDNN(cudnnCreateTensorDescriptor(&dx_desc));
  REQUIRE_CUDNN(cudnnCreateTensorDescriptor(&parameter_desc));
  REQUIRE_CUDNN(cudnnCreateTensorDescriptor(&mismatched_desc));
  REQUIRE_CUDNN(cudnnSetTensor4dDescriptor(x_desc, CUDNN_TENSOR_NCHW,
                                           data_type, N, C, H, W));
  REQUIRE_CUDNN(cudnnSetTensor4dDescriptor(y_desc, CUDNN_TENSOR_NCHW,
                                           data_type, N, C, H, W));
  REQUIRE_CUDNN(cudnnSetTensor4dDescriptor(dy_desc, CUDNN_TENSOR_NCHW,
                                           data_type, N, C, H, W));
  REQUIRE_CUDNN(cudnnSetTensor4dDescriptor(dx_desc, CUDNN_TENSOR_NCHW,
                                           data_type, N, C, H, W));
  REQUIRE_CUDNN(cudnnSetTensor4dDescriptor(parameter_desc, CUDNN_TENSOR_NCHW,
                                           CUDNN_DATA_FLOAT, 1, C, 1, 1));
  REQUIRE_CUDNN(cudnnSetTensor4dDescriptor(mismatched_desc, CUDNN_TENSOR_NCHW,
                                           CUDNN_DATA_FLOAT, N, C, H, W));

  REQUIRE_CUDNN(cudnnGetBatchNormalizationForwardTrainingExWorkspaceSize(
      handle, CUDNN_BATCHNORM_SPATIAL, CUDNN_BATCHNORM_OPS_BN, x_desc,
      NULL, y_desc, parameter_desc, NULL, &workspace_size));
  if (workspace_size != 0) {
    fail("unexpected BatchNorm forward workspace size", (int)workspace_size);
    goto cleanup;
  }
  REQUIRE_CUDNN(cudnnGetBatchNormalizationTrainingExReserveSpaceSize(
      handle, CUDNN_BATCHNORM_SPATIAL, CUDNN_BATCHNORM_OPS_BN, NULL,
      x_desc, &reserve_size));
  if (reserve_size != 0) {
    fail("unexpected BatchNorm reserve-space size", (int)reserve_size);
    goto cleanup;
  }

  cudnnStatus_t status = cudnnGetBatchNormalizationForwardTrainingExWorkspaceSize(
      handle, CUDNN_BATCHNORM_SPATIAL, CUDNN_BATCHNORM_OPS_BN, x_desc,
      NULL, mismatched_desc, parameter_desc, NULL, &workspace_size);
  if (status != CUDNN_STATUS_NOT_SUPPORTED) {
    fail("mismatched 16-bit input/Float output rejection", (int)status);
    goto cleanup;
  }

  REQUIRE_CUDNN(cudnnBatchNormalizationForwardTrainingEx(
      handle, CUDNN_BATCHNORM_SPATIAL, CUDNN_BATCHNORM_OPS_BN,
      &one, &zero, x_desc, x.data, NULL, NULL, y_desc, y.data,
      parameter_desc, scale, bias, average_factor, running_mean, running_var,
      epsilon, saved_mean, saved_inverse, NULL, NULL, 0, NULL, 0));
  REQUIRE_CUDA(cudaDeviceSynchronize());
  if (!check_data_pattern(&y, expected_y)) {
    fail("16-bit output values", -1);
    goto cleanup;
  }
  if (!guards_are_intact(&y)) {
    fail("16-bit output 2-byte-offset guards", -1);
    goto cleanup;
  }

  REQUIRE_CUDNN(cudnnGetBatchNormalizationBackwardExWorkspaceSize(
      handle, CUDNN_BATCHNORM_SPATIAL, CUDNN_BATCHNORM_OPS_BN,
      x_desc, y_desc, dy_desc, NULL, dx_desc, parameter_desc, NULL,
      &workspace_size));
  if (workspace_size != 0) {
    fail("unexpected BatchNorm backward workspace size", (int)workspace_size);
    goto cleanup;
  }
  status = cudnnGetBatchNormalizationBackwardExWorkspaceSize(
      handle, CUDNN_BATCHNORM_SPATIAL, CUDNN_BATCHNORM_OPS_BN,
      x_desc, y_desc, mismatched_desc, NULL, dx_desc, parameter_desc, NULL,
      &workspace_size);
  if (status != CUDNN_STATUS_NOT_SUPPORTED) {
    fail("mismatched 16-bit input/Float gradient rejection", (int)status);
    goto cleanup;
  }
  REQUIRE_CUDNN(cudnnBatchNormalizationBackwardEx(
      handle, CUDNN_BATCHNORM_SPATIAL, CUDNN_BATCHNORM_OPS_BN,
      &one, &zero, &one, &zero, x_desc, x.data, y_desc, y.data,
      dy_desc, dy.data, NULL, NULL, dx_desc, dx.data, parameter_desc,
      scale, bias, dscale, dbias, epsilon, saved_mean, saved_inverse,
      NULL, NULL, 0, NULL, 0));
  REQUIRE_CUDA(cudaDeviceSynchronize());
  if (!check_data_pattern(&dx, expected_dx)) {
    fail("16-bit input-gradient values", -1);
    goto cleanup;
  }
  if (!guards_are_intact(&dx) || !guards_are_intact(&x) ||
      !guards_are_intact(&dy)) {
    fail("16-bit input/gradient 2-byte-offset guards", -1);
    goto cleanup;
  }

  float host_dscale[C], host_dbias[C], result_mean[C], result_var[C];
  float result_saved_mean[C], result_saved_inverse[C];
  REQUIRE_CUDA(cudaMemcpy(host_dscale, dscale, sizeof(host_dscale), cudaMemcpyDeviceToHost));
  REQUIRE_CUDA(cudaMemcpy(host_dbias, dbias, sizeof(host_dbias), cudaMemcpyDeviceToHost));
  REQUIRE_CUDA(cudaMemcpy(result_mean, running_mean, sizeof(result_mean), cudaMemcpyDeviceToHost));
  REQUIRE_CUDA(cudaMemcpy(result_var, running_var, sizeof(result_var), cudaMemcpyDeviceToHost));
  REQUIRE_CUDA(cudaMemcpy(result_saved_mean, saved_mean,
                           sizeof(result_saved_mean), cudaMemcpyDeviceToHost));
  REQUIRE_CUDA(cudaMemcpy(result_saved_inverse, saved_inverse,
                           sizeof(result_saved_inverse), cudaMemcpyDeviceToHost));
  for (int channel = 0; channel < C; ++channel) {
    const double unbiased_variance = (double)PER_CHANNEL / (PER_CHANNEL - 1);
    const double expected_mean = (1.0 - average_factor) * host_mean[channel] +
                                  average_factor * batch_mean[channel];
    const double expected_var = (1.0 - average_factor) * host_variance[channel] +
                                 average_factor * unbiased_variance;
    if (!(fabs(host_dscale[channel] - expected_scale_gradient[channel]) < 1e-6 &&
          host_dbias[channel] == expected_bias_gradient[channel] &&
          fabs(result_mean[channel] - expected_mean) < 1e-6 &&
          fabs(result_var[channel] - expected_var) < 1e-6 &&
          result_saved_mean[channel] == batch_mean[channel] &&
          fabs(result_saved_inverse[channel] - inverse) < 1e-6)) {
      fail("FP32 BatchNorm parameters or running-stat reference", -1);
      goto cleanup;
    }
  }

  printf("PASS cuDNN %s BatchNorm forward/backward with FP32 parameters and 2-byte-offset data buffers\n", name);
  result = 0;

cleanup:
  if (handle)
    cudnnDestroy(handle);
  if (x_desc) cudnnDestroyTensorDescriptor(x_desc);
  if (y_desc) cudnnDestroyTensorDescriptor(y_desc);
  if (dy_desc) cudnnDestroyTensorDescriptor(dy_desc);
  if (dx_desc) cudnnDestroyTensorDescriptor(dx_desc);
  if (parameter_desc) cudnnDestroyTensorDescriptor(parameter_desc);
  if (mismatched_desc) cudnnDestroyTensorDescriptor(mismatched_desc);
  cudaFree(x.base); cudaFree(y.base); cudaFree(dy.base); cudaFree(dx.base);
  cudaFree(scale); cudaFree(bias); cudaFree(running_mean); cudaFree(running_var);
  cudaFree(saved_mean); cudaFree(saved_inverse); cudaFree(dscale); cudaFree(dbias);
  return result;
}

int main(void) {
  if (run_case(CUDNN_DATA_HALF, "FP16"))
    return EXIT_FAILURE;
  return run_case(CUDNN_DATA_BFLOAT16, "BF16");
}
