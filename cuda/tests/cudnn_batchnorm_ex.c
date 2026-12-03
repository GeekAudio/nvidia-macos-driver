#include "cudnn.h"
#include <cuda_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define CUDA(call) do { \
  cudaError_t result = (call); \
  if (result != cudaSuccess) { \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(result)); \
    exit(1); \
  } \
} while (0)

#define DNN(call) do { \
  cudnnStatus_t result = (call); \
  if (result != CUDNN_STATUS_SUCCESS) { \
    fprintf(stderr, "%s:%d: %s returned %d\n", __FILE__, __LINE__, #call, result); \
    exit(1); \
  } \
} while (0)

#define REQUIRE(expr) do { \
  if (!(expr)) { \
    fprintf(stderr, "%s:%d: assertion failed: %s\n", __FILE__, __LINE__, #expr); \
    exit(1); \
  } \
} while (0)

enum { ELEMENTS = 8, CHANNELS = 2, SAMPLES_PER_CHANNEL = 4 };

static void check_close(const char *name, const float *actual,
                        const float *expected, int count) {
  for (int i = 0; i < count; ++i) {
    const float tolerance = 2e-5f * fmaxf(1.0f, fabsf(expected[i]));
    if (!(fabsf(actual[i] - expected[i]) <= tolerance)) {
      fprintf(stderr, "%s[%d]: got %.9g expected %.9g\n",
              name, i, actual[i], expected[i]);
      exit(1);
    }
  }
}

int main(void) {
  const float x_host[ELEMENTS] = {1, 2, -1, 0, 3, 4, 1, 2};
  const float dy_host[ELEMENTS] = {1, -1, 0.5f, 2, -2, 1, 3, -1};
  const float scale_host[CHANNELS] = {2, 0.5f};
  const float bias_host[CHANNELS] = {0.25f, -0.5f};
  float output_host[ELEMENTS], dx_host[ELEMENTS];
  float running_mean_host[CHANNELS], running_variance_host[CHANNELS];
  float saved_mean_host[CHANNELS], saved_inverse_host[CHANNELS];
  float dscale_host[CHANNELS], dbias_host[CHANNELS];
  const float alpha = 1.0f, beta = 0.0f;
  const double epsilon = 0.015625;

  cudnnHandle_t handle;
  cudnnTensorDescriptor_t x_desc, y_desc, dy_desc, dx_desc, parameter_desc;
  DNN(cudnnCreate(&handle));
  DNN(cudnnCreateTensorDescriptor(&x_desc));
  DNN(cudnnCreateTensorDescriptor(&y_desc));
  DNN(cudnnCreateTensorDescriptor(&dy_desc));
  DNN(cudnnCreateTensorDescriptor(&dx_desc));
  DNN(cudnnCreateTensorDescriptor(&parameter_desc));
  DNN(cudnnSetTensor4dDescriptor(x_desc, CUDNN_TENSOR_NCHW,
      CUDNN_DATA_FLOAT, 1, CHANNELS, 2, 2));
  DNN(cudnnSetTensor4dDescriptor(y_desc, CUDNN_TENSOR_NCHW,
      CUDNN_DATA_FLOAT, 1, CHANNELS, 2, 2));
  DNN(cudnnSetTensor4dDescriptor(dy_desc, CUDNN_TENSOR_NCHW,
      CUDNN_DATA_FLOAT, 1, CHANNELS, 2, 2));
  DNN(cudnnSetTensor4dDescriptor(dx_desc, CUDNN_TENSOR_NCHW,
      CUDNN_DATA_FLOAT, 1, CHANNELS, 2, 2));
  DNN(cudnnSetTensor4dDescriptor(parameter_desc, CUDNN_TENSOR_NCHW,
      CUDNN_DATA_FLOAT, 1, CHANNELS, 1, 1));

  size_t forward_workspace = (size_t)-1;
  size_t backward_workspace = (size_t)-1;
  size_t reserve_space = (size_t)-1;
  DNN(cudnnGetBatchNormalizationForwardTrainingExWorkspaceSize(handle,
      CUDNN_BATCHNORM_SPATIAL, CUDNN_BATCHNORM_OPS_BN,
      x_desc, NULL, y_desc, parameter_desc, NULL, &forward_workspace));
  DNN(cudnnGetBatchNormalizationBackwardExWorkspaceSize(handle,
      CUDNN_BATCHNORM_SPATIAL, CUDNN_BATCHNORM_OPS_BN,
      x_desc, NULL, dy_desc, NULL, dx_desc, parameter_desc, NULL,
      &backward_workspace));
  DNN(cudnnGetBatchNormalizationTrainingExReserveSpaceSize(handle,
      CUDNN_BATCHNORM_SPATIAL, CUDNN_BATCHNORM_OPS_BN, NULL, x_desc,
      &reserve_space));
  REQUIRE(forward_workspace == 0 && backward_workspace == 0 && reserve_space == 0);
  REQUIRE(cudnnGetBatchNormalizationForwardTrainingExWorkspaceSize(handle,
      CUDNN_BATCHNORM_SPATIAL, CUDNN_BATCHNORM_OPS_BN_ACTIVATION,
      x_desc, NULL, y_desc, parameter_desc, NULL, &forward_workspace)
      == CUDNN_STATUS_NOT_SUPPORTED);
  REQUIRE(cudnnGetBatchNormalizationTrainingExReserveSpaceSize(handle,
      CUDNN_BATCHNORM_SPATIAL, (cudnnBatchNormOps_t)77, NULL, x_desc,
      &reserve_space) == CUDNN_STATUS_BAD_PARAM);

  float *x, *dy, *scale, *bias, *output, *running_mean, *running_variance;
  float *saved_mean, *saved_inverse, *dx, *dscale, *dbias;
  CUDA(cudaMalloc((void **)&x, sizeof(x_host)));
  CUDA(cudaMalloc((void **)&dy, sizeof(dy_host)));
  CUDA(cudaMalloc((void **)&scale, sizeof(scale_host)));
  CUDA(cudaMalloc((void **)&bias, sizeof(bias_host)));
  CUDA(cudaMalloc((void **)&output, sizeof(output_host)));
  CUDA(cudaMalloc((void **)&running_mean, sizeof(running_mean_host)));
  CUDA(cudaMalloc((void **)&running_variance, sizeof(running_variance_host)));
  CUDA(cudaMalloc((void **)&saved_mean, sizeof(saved_mean_host)));
  CUDA(cudaMalloc((void **)&saved_inverse, sizeof(saved_inverse_host)));
  CUDA(cudaMalloc((void **)&dx, sizeof(dx_host)));
  CUDA(cudaMalloc((void **)&dscale, sizeof(dscale_host)));
  CUDA(cudaMalloc((void **)&dbias, sizeof(dbias_host)));
  CUDA(cudaMemcpy(x, x_host, sizeof(x_host), cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(dy, dy_host, sizeof(dy_host), cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(scale, scale_host, sizeof(scale_host), cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(bias, bias_host, sizeof(bias_host), cudaMemcpyHostToDevice));
  CUDA(cudaMemset(output, 0, sizeof(output_host)));
  CUDA(cudaMemset(running_mean, 0, sizeof(running_mean_host)));
  CUDA(cudaMemset(running_variance, 0, sizeof(running_variance_host)));
  CUDA(cudaMemset(saved_mean, 0, sizeof(saved_mean_host)));
  CUDA(cudaMemset(saved_inverse, 0, sizeof(saved_inverse_host)));
  CUDA(cudaMemset(dx, 0, sizeof(dx_host)));
  CUDA(cudaMemset(dscale, 0, sizeof(dscale_host)));
  CUDA(cudaMemset(dbias, 0, sizeof(dbias_host)));

  REQUIRE(cudnnBatchNormalizationForwardTrainingEx(handle,
      CUDNN_BATCHNORM_SPATIAL, CUDNN_BATCHNORM_OPS_BN_ACTIVATION,
      &alpha, &beta, x_desc, x, NULL, NULL, y_desc, output, parameter_desc,
      scale, bias, 1.0, running_mean, running_variance, epsilon, saved_mean,
      saved_inverse, NULL, NULL, 0, NULL, 0) == CUDNN_STATUS_NOT_SUPPORTED);
  REQUIRE(cudnnBatchNormalizationBackwardEx(handle,
      CUDNN_BATCHNORM_SPATIAL, CUDNN_BATCHNORM_OPS_BN_ADD_ACTIVATION,
      &alpha, &beta, &alpha, &beta, x_desc, x, NULL, NULL, dy_desc, dy,
      NULL, NULL, dx_desc, dx, parameter_desc, scale, NULL, dscale, dbias,
      epsilon, NULL, NULL, NULL, NULL, 0, NULL, 0)
      == CUDNN_STATUS_NOT_SUPPORTED);

  DNN(cudnnBatchNormalizationForwardTrainingEx(handle,
      CUDNN_BATCHNORM_SPATIAL, CUDNN_BATCHNORM_OPS_BN, &alpha, &beta,
      x_desc, x, NULL, NULL, y_desc, output, parameter_desc, scale, bias,
      1.0, running_mean, running_variance, epsilon, saved_mean, saved_inverse,
      NULL, NULL, 0, NULL, 0));
  CUDA(cudaDeviceSynchronize());
  CUDA(cudaMemcpy(output_host, output, sizeof(output_host), cudaMemcpyDeviceToHost));
  CUDA(cudaMemcpy(running_mean_host, running_mean, sizeof(running_mean_host), cudaMemcpyDeviceToHost));
  CUDA(cudaMemcpy(running_variance_host, running_variance, sizeof(running_variance_host), cudaMemcpyDeviceToHost));
  CUDA(cudaMemcpy(saved_mean_host, saved_mean, sizeof(saved_mean_host), cudaMemcpyDeviceToHost));
  CUDA(cudaMemcpy(saved_inverse_host, saved_inverse, sizeof(saved_inverse_host), cudaMemcpyDeviceToHost));

  float expected_output[ELEMENTS], expected_mean[CHANNELS];
  float expected_inverse[CHANNELS], expected_variance[CHANNELS];
  for (int c = 0; c < CHANNELS; ++c) {
    double mean = 0.0, variance = 0.0;
    for (int i = 0; i < SAMPLES_PER_CHANNEL; ++i)
      mean += x_host[c * SAMPLES_PER_CHANNEL + i] / SAMPLES_PER_CHANNEL;
    for (int i = 0; i < SAMPLES_PER_CHANNEL; ++i) {
      const double delta = x_host[c * SAMPLES_PER_CHANNEL + i] - mean;
      variance += delta * delta / SAMPLES_PER_CHANNEL;
    }
    const double inv = 1.0 / sqrt(variance + epsilon);
    expected_mean[c] = (float)mean;
    expected_inverse[c] = (float)inv;
    expected_variance[c] = (float)(variance * SAMPLES_PER_CHANNEL /
                                   (SAMPLES_PER_CHANNEL - 1));
    for (int i = 0; i < SAMPLES_PER_CHANNEL; ++i) {
      const int index = c * SAMPLES_PER_CHANNEL + i;
      expected_output[index] = (float)(scale_host[c] *
          (x_host[index] - mean) * inv + bias_host[c]);
    }
  }
  check_close("forward", output_host, expected_output, ELEMENTS);
  check_close("running mean", running_mean_host, expected_mean, CHANNELS);
  check_close("running variance", running_variance_host, expected_variance, CHANNELS);
  check_close("saved mean", saved_mean_host, expected_mean, CHANNELS);
  check_close("saved inverse variance", saved_inverse_host, expected_inverse, CHANNELS);

  DNN(cudnnBatchNormalizationBackwardEx(handle,
      CUDNN_BATCHNORM_SPATIAL, CUDNN_BATCHNORM_OPS_BN,
      &alpha, &beta, &alpha, &beta, x_desc, x, NULL, NULL, dy_desc, dy,
      NULL, NULL, dx_desc, dx, parameter_desc, scale, NULL, dscale, dbias,
      epsilon, saved_mean, saved_inverse, NULL, NULL, 0, NULL, 0));
  CUDA(cudaDeviceSynchronize());
  CUDA(cudaMemcpy(dx_host, dx, sizeof(dx_host), cudaMemcpyDeviceToHost));
  CUDA(cudaMemcpy(dscale_host, dscale, sizeof(dscale_host), cudaMemcpyDeviceToHost));
  CUDA(cudaMemcpy(dbias_host, dbias, sizeof(dbias_host), cudaMemcpyDeviceToHost));

  float expected_dx[ELEMENTS], expected_dscale[CHANNELS], expected_dbias[CHANNELS];
  for (int c = 0; c < CHANNELS; ++c) {
    double sum_dy = 0.0, sum_dy_xhat = 0.0;
    for (int i = 0; i < SAMPLES_PER_CHANNEL; ++i) {
      const int index = c * SAMPLES_PER_CHANNEL + i;
      const double xhat = (x_host[index] - saved_mean_host[c]) * saved_inverse_host[c];
      sum_dy += dy_host[index];
      sum_dy_xhat += dy_host[index] * xhat;
    }
    expected_dbias[c] = (float)sum_dy;
    expected_dscale[c] = (float)sum_dy_xhat;
    for (int i = 0; i < SAMPLES_PER_CHANNEL; ++i) {
      const int index = c * SAMPLES_PER_CHANNEL + i;
      const double xhat = (x_host[index] - saved_mean_host[c]) * saved_inverse_host[c];
      expected_dx[index] = (float)(scale_host[c] * saved_inverse_host[c] /
          SAMPLES_PER_CHANNEL * (SAMPLES_PER_CHANNEL * dy_host[index] -
                                 sum_dy - xhat * sum_dy_xhat));
    }
  }
  check_close("backward dx", dx_host, expected_dx, ELEMENTS);
  check_close("backward dscale", dscale_host, expected_dscale, CHANNELS);
  check_close("backward dbias", dbias_host, expected_dbias, CHANNELS);
  puts("PASS cuDNN BatchNorm Ex BN-only query/forward/backward CPU reference");

  CUDA(cudaFree(x));
  CUDA(cudaFree(dy));
  CUDA(cudaFree(scale));
  CUDA(cudaFree(bias));
  CUDA(cudaFree(output));
  CUDA(cudaFree(running_mean));
  CUDA(cudaFree(running_variance));
  CUDA(cudaFree(saved_mean));
  CUDA(cudaFree(saved_inverse));
  CUDA(cudaFree(dx));
  CUDA(cudaFree(dscale));
  CUDA(cudaFree(dbias));
  DNN(cudnnDestroyTensorDescriptor(parameter_desc));
  DNN(cudnnDestroyTensorDescriptor(dx_desc));
  DNN(cudnnDestroyTensorDescriptor(dy_desc));
  DNN(cudnnDestroyTensorDescriptor(y_desc));
  DNN(cudnnDestroyTensorDescriptor(x_desc));
  DNN(cudnnDestroy(handle));
  return 0;
}
