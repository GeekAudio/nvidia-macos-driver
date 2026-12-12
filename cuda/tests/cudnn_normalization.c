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

static void run_rank5(void) {
  enum { N = 1, C = 2, D = 2, H = 2, W = 2, ELEMENTS = N * C * D * H * W };
  const int dimensions[5] = {N, C, D, H, W};
  const int strides[5] = {C * D * H * W, D * H * W, H * W, W, 1};
  const float x_host[ELEMENTS] = {
      -1.5f, 0.5f, -1.5f, 0.5f, -1.5f, 0.5f, -1.5f, 0.5f,
      -0.75f, 1.25f, -0.75f, 1.25f, -0.75f, 1.25f, -0.75f, 1.25f};
  const float dy_host[ELEMENTS] = {
      1.0f, -1.0f, 0.5f, 2.0f, -2.0f, 1.0f, 3.0f, -1.0f,
      -1.0f, 0.25f, 1.5f, -0.5f, 2.0f, -2.0f, 0.75f, 1.25f};
  const float scale_host[C] = {2.0f, 3.0f};
  const float bias_host[C] = {0.5f, -0.25f};
  const float mean_host[C] = {-0.5f, 0.25f};
  const float variance_host[C] = {1.0f, 1.0f};
  const float pa_scale_host[ELEMENTS] = {
      0.50f, 0.55f, 0.60f, 0.65f, 0.70f, 0.75f, 0.80f, 0.85f,
      0.90f, 0.95f, 1.00f, 1.05f, 1.10f, 1.15f, 1.20f, 1.25f};
  const float pa_bias_host[ELEMENTS] = {
      -0.25f, -0.20f, -0.15f, -0.10f, -0.05f, 0.00f, 0.05f, 0.10f,
      0.15f, 0.20f, 0.25f, 0.30f, 0.35f, 0.40f, 0.45f, 0.50f};
  float pa_mean_host[ELEMENTS], pa_variance_host[ELEMENTS];
  float expected[ELEMENTS], actual[ELEMENTS];
  float expected_dx[ELEMENTS];
  float expected_dscale[C], expected_dbias[C];
  const float alpha = 1.0f, beta = 0.0f;
  const double epsilon = 0.015625;
  const double inverse = 1.0 / sqrt(1.0 + epsilon);

  for (int i = 0; i < ELEMENTS; ++i) {
    pa_mean_host[i] = -0.5f + 0.125f * i;
    pa_variance_host[i] = 0.5f + 0.0625f * i;
  }

  cudnnHandle_t handle;
  cudnnTensorDescriptor_t x_desc, y_desc, dy_desc, dx_desc;
  cudnnTensorDescriptor_t scale_desc, mean_desc;
  cudnnTensorDescriptor_t pa_scale_desc, pa_mean_desc;
  DNN(cudnnCreate(&handle));
  DNN(cudnnCreateTensorDescriptor(&x_desc));
  DNN(cudnnCreateTensorDescriptor(&y_desc));
  DNN(cudnnCreateTensorDescriptor(&dy_desc));
  DNN(cudnnCreateTensorDescriptor(&dx_desc));
  DNN(cudnnCreateTensorDescriptor(&scale_desc));
  DNN(cudnnCreateTensorDescriptor(&mean_desc));
  DNN(cudnnCreateTensorDescriptor(&pa_scale_desc));
  DNN(cudnnCreateTensorDescriptor(&pa_mean_desc));
  DNN(cudnnSetTensorNdDescriptor(x_desc, CUDNN_DATA_FLOAT, 5,
                                 dimensions, strides));
  DNN(cudnnSetTensorNdDescriptor(y_desc, CUDNN_DATA_FLOAT, 5,
                                 dimensions, strides));
  DNN(cudnnSetTensorNdDescriptor(dy_desc, CUDNN_DATA_FLOAT, 5,
                                 dimensions, strides));
  DNN(cudnnSetTensorNdDescriptor(dx_desc, CUDNN_DATA_FLOAT, 5,
                                 dimensions, strides));
  DNN(cudnnDeriveNormTensorDescriptor(scale_desc, mean_desc, x_desc,
                                      CUDNN_NORM_PER_CHANNEL, 1));
  DNN(cudnnDeriveNormTensorDescriptor(pa_scale_desc, pa_mean_desc, x_desc,
                                      CUDNN_NORM_PER_ACTIVATION, 1));

  int parameter_rank = 0, parameter_dimensions[5] = {0}, parameter_strides[5] = {0};
  cudnnDataType_t parameter_type;
  DNN(cudnnGetTensorNdDescriptor(scale_desc, 5, &parameter_type,
                                 &parameter_rank, parameter_dimensions,
                                 parameter_strides));
  REQUIRE(parameter_type == CUDNN_DATA_FLOAT && parameter_rank == 5 &&
          parameter_dimensions[0] == 1 && parameter_dimensions[1] == C &&
          parameter_dimensions[2] == 1 && parameter_dimensions[3] == 1 &&
          parameter_dimensions[4] == 1);
  DNN(cudnnGetTensorNdDescriptor(pa_scale_desc, 5, &parameter_type,
                                 &parameter_rank, parameter_dimensions,
                                 parameter_strides));
  REQUIRE(parameter_type == CUDNN_DATA_FLOAT && parameter_rank == 5 &&
          parameter_dimensions[0] == N && parameter_dimensions[1] == C &&
          parameter_dimensions[2] == D && parameter_dimensions[3] == H &&
          parameter_dimensions[4] == W);

  size_t forward_workspace = (size_t)-1;
  size_t backward_workspace = (size_t)-1;
  size_t reserve_space = (size_t)-1;
  DNN(cudnnGetNormalizationForwardTrainingWorkspaceSize(
      handle, CUDNN_NORM_PER_CHANNEL, CUDNN_NORM_OPS_NORM,
      CUDNN_NORM_ALGO_STANDARD, x_desc, NULL, y_desc, scale_desc, NULL,
      mean_desc, &forward_workspace, 1));
  DNN(cudnnGetNormalizationBackwardWorkspaceSize(
      handle, CUDNN_NORM_PER_CHANNEL, CUDNN_NORM_OPS_NORM,
      CUDNN_NORM_ALGO_STANDARD, x_desc, y_desc, dy_desc, NULL, dx_desc,
      scale_desc, NULL, mean_desc, &backward_workspace, 1));
  DNN(cudnnGetNormalizationTrainingReserveSpaceSize(
      handle, CUDNN_NORM_PER_CHANNEL, CUDNN_NORM_OPS_NORM,
      CUDNN_NORM_ALGO_STANDARD, NULL, x_desc, &reserve_space, 1));
  REQUIRE(forward_workspace == 0 && backward_workspace == 0 &&
          reserve_space == 0);

  float *x, *dy, *y, *dx, *scale, *bias, *estimated_mean, *estimated_variance;
  float *pa_scale, *pa_bias, *pa_mean, *pa_variance;
  float *running_mean, *running_variance, *saved_mean, *saved_inverse;
  float *dscale, *dbias;
  CUDA(cudaMalloc((void **)&x, sizeof(x_host)));
  CUDA(cudaMalloc((void **)&dy, sizeof(dy_host)));
  CUDA(cudaMalloc((void **)&y, sizeof(expected)));
  CUDA(cudaMalloc((void **)&dx, sizeof(expected_dx)));
  CUDA(cudaMalloc((void **)&scale, sizeof(scale_host)));
  CUDA(cudaMalloc((void **)&bias, sizeof(bias_host)));
  CUDA(cudaMalloc((void **)&estimated_mean, sizeof(mean_host)));
  CUDA(cudaMalloc((void **)&estimated_variance, sizeof(variance_host)));
  CUDA(cudaMalloc((void **)&pa_scale, sizeof(pa_scale_host)));
  CUDA(cudaMalloc((void **)&pa_bias, sizeof(pa_bias_host)));
  CUDA(cudaMalloc((void **)&pa_mean, sizeof(pa_mean_host)));
  CUDA(cudaMalloc((void **)&pa_variance, sizeof(pa_variance_host)));
  CUDA(cudaMalloc((void **)&running_mean, sizeof(mean_host)));
  CUDA(cudaMalloc((void **)&running_variance, sizeof(variance_host)));
  CUDA(cudaMalloc((void **)&saved_mean, sizeof(mean_host)));
  CUDA(cudaMalloc((void **)&saved_inverse, sizeof(variance_host)));
  CUDA(cudaMalloc((void **)&dscale, sizeof(scale_host)));
  CUDA(cudaMalloc((void **)&dbias, sizeof(bias_host)));
  CUDA(cudaMemcpy(x, x_host, sizeof(x_host), cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(dy, dy_host, sizeof(dy_host), cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(scale, scale_host, sizeof(scale_host), cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(bias, bias_host, sizeof(bias_host), cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(estimated_mean, mean_host, sizeof(mean_host), cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(estimated_variance, variance_host, sizeof(variance_host), cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(pa_scale, pa_scale_host, sizeof(pa_scale_host), cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(pa_bias, pa_bias_host, sizeof(pa_bias_host), cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(pa_mean, pa_mean_host, sizeof(pa_mean_host), cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(pa_variance, pa_variance_host, sizeof(pa_variance_host), cudaMemcpyHostToDevice));

  for (int c = 0; c < C; ++c) {
    for (int i = 0; i < D * H * W; ++i) {
      const int index = c * D * H * W + i;
      expected[index] = scale_host[c] *
          (x_host[index] - mean_host[c]) /
          sqrtf(variance_host[c] + (float)epsilon) + bias_host[c];
    }
  }
  DNN(cudnnNormalizationForwardInference(
      handle, CUDNN_NORM_PER_CHANNEL, CUDNN_NORM_OPS_NORM,
      CUDNN_NORM_ALGO_STANDARD, &alpha, &beta, x_desc, x, scale_desc, scale,
      bias, mean_desc, estimated_mean, estimated_variance, NULL, NULL, NULL,
      y_desc, y, epsilon, 1));
  CUDA(cudaDeviceSynchronize());
  CUDA(cudaMemcpy(actual, y, sizeof(actual), cudaMemcpyDeviceToHost));
  check_close("rank-5 normalization inference", actual, expected, ELEMENTS);

  for (int i = 0; i < ELEMENTS; ++i)
    expected[i] = pa_scale_host[i] *
        (x_host[i] - pa_mean_host[i]) /
        sqrtf(pa_variance_host[i] + (float)epsilon) + pa_bias_host[i];
  DNN(cudnnNormalizationForwardInference(
      handle, CUDNN_NORM_PER_ACTIVATION, CUDNN_NORM_OPS_NORM,
      CUDNN_NORM_ALGO_STANDARD, &alpha, &beta, x_desc, x, pa_scale_desc,
      pa_scale, pa_bias, pa_mean_desc, pa_mean, pa_variance, NULL, NULL, NULL,
      y_desc, y, epsilon, 1));
  CUDA(cudaDeviceSynchronize());
  CUDA(cudaMemcpy(actual, y, sizeof(actual), cudaMemcpyDeviceToHost));
  check_close("rank-5 per-activation normalization inference", actual,
              expected, ELEMENTS);

  for (int c = 0; c < C; ++c) {
    double sum_dy = 0.0, sum_dy_xhat = 0.0;
    for (int i = 0; i < D * H * W; ++i) {
      const int index = c * D * H * W + i;
      const double xhat = (x_host[index] - mean_host[c]) * inverse;
      sum_dy += dy_host[index];
      sum_dy_xhat += dy_host[index] * xhat;
      expected[index] = (float)(scale_host[c] *
          (x_host[index] - mean_host[c]) * inverse + bias_host[c]);
    }
    expected_dscale[c] = (float)sum_dy_xhat;
    expected_dbias[c] = (float)sum_dy;
    for (int i = 0; i < D * H * W; ++i) {
      const int index = c * D * H * W + i;
      const double xhat = (x_host[index] - mean_host[c]) * inverse;
      expected_dx[index] = (float)(scale_host[c] * inverse /
          (D * H * W) * (D * H * W * dy_host[index] - sum_dy -
                          xhat * sum_dy_xhat));
    }
  }
  CUDA(cudaMemset(running_mean, 0, sizeof(mean_host)));
  CUDA(cudaMemset(running_variance, 0, sizeof(variance_host)));
  CUDA(cudaMemset(saved_mean, 0, sizeof(mean_host)));
  CUDA(cudaMemset(saved_inverse, 0, sizeof(variance_host)));
  DNN(cudnnNormalizationForwardTraining(
      handle, CUDNN_NORM_PER_CHANNEL, CUDNN_NORM_OPS_NORM,
      CUDNN_NORM_ALGO_STANDARD, &alpha, &beta, x_desc, x, scale_desc, scale,
      bias, 1.0, mean_desc, running_mean, running_variance, epsilon,
      saved_mean, saved_inverse, NULL, NULL, NULL, y_desc, y, NULL, 0, NULL,
      0, 1));
  CUDA(cudaDeviceSynchronize());
  CUDA(cudaMemcpy(actual, y, sizeof(actual), cudaMemcpyDeviceToHost));
  check_close("rank-5 normalization training", actual, expected, ELEMENTS);
  DNN(cudnnNormalizationBackward(
      handle, CUDNN_NORM_PER_CHANNEL, CUDNN_NORM_OPS_NORM,
      CUDNN_NORM_ALGO_STANDARD, &alpha, &beta, &alpha, &beta, x_desc, x,
      NULL, NULL, dy_desc, dy, NULL, NULL, dx_desc, dx, scale_desc, scale,
      NULL, dscale, dbias, epsilon, mean_desc, saved_mean, saved_inverse,
      NULL, NULL, 0, NULL, 0, 1));
  CUDA(cudaDeviceSynchronize());
  CUDA(cudaMemcpy(actual, dx, sizeof(actual), cudaMemcpyDeviceToHost));
  check_close("rank-5 normalization backward", actual, expected_dx, ELEMENTS);
  float result_scale[C], result_bias[C];
  CUDA(cudaMemcpy(result_scale, dscale, sizeof(result_scale), cudaMemcpyDeviceToHost));
  CUDA(cudaMemcpy(result_bias, dbias, sizeof(result_bias), cudaMemcpyDeviceToHost));
  check_close("rank-5 normalization dscale", result_scale, expected_dscale, C);
  check_close("rank-5 normalization dbias", result_bias, expected_dbias, C);
  puts("PASS cuDNN Legacy Normalization rank-5 inference/training/backward");

  CUDA(cudaFree(x));
  CUDA(cudaFree(dy));
  CUDA(cudaFree(y));
  CUDA(cudaFree(dx));
  CUDA(cudaFree(scale));
  CUDA(cudaFree(bias));
  CUDA(cudaFree(estimated_mean));
  CUDA(cudaFree(estimated_variance));
  CUDA(cudaFree(pa_scale));
  CUDA(cudaFree(pa_bias));
  CUDA(cudaFree(pa_mean));
  CUDA(cudaFree(pa_variance));
  CUDA(cudaFree(running_mean));
  CUDA(cudaFree(running_variance));
  CUDA(cudaFree(saved_mean));
  CUDA(cudaFree(saved_inverse));
  CUDA(cudaFree(dscale));
  CUDA(cudaFree(dbias));
  DNN(cudnnDestroyTensorDescriptor(mean_desc));
  DNN(cudnnDestroyTensorDescriptor(scale_desc));
  DNN(cudnnDestroyTensorDescriptor(pa_mean_desc));
  DNN(cudnnDestroyTensorDescriptor(pa_scale_desc));
  DNN(cudnnDestroyTensorDescriptor(dx_desc));
  DNN(cudnnDestroyTensorDescriptor(dy_desc));
  DNN(cudnnDestroyTensorDescriptor(y_desc));
  DNN(cudnnDestroyTensorDescriptor(x_desc));
  DNN(cudnnDestroy(handle));
}

int main(void) {
  const float x_host[ELEMENTS] = {1, 2, -1, 0, 3, 4, 1, 2};
  const float dy_host[ELEMENTS] = {1, -1, 0.5f, 2, -2, 1, 3, -1};
  const float scale_host[CHANNELS] = {2, 0.5f};
  const float bias_host[CHANNELS] = {0.25f, -0.5f};
  const float mean_host[CHANNELS] = {0.5f, 2.5f};
  const float variance_host[CHANNELS] = {1.5f, 2.0f};
  float pa_scale_host[ELEMENTS], pa_bias_host[ELEMENTS];
  float pa_mean_host[ELEMENTS], pa_variance_host[ELEMENTS];
  float pa_inference_host[ELEMENTS];
  float inference_host[ELEMENTS], training_host[ELEMENTS], dx_host[ELEMENTS];
  float running_mean_host[CHANNELS], running_variance_host[CHANNELS];
  float saved_mean_host[CHANNELS], saved_inverse_host[CHANNELS];
  float dscale_host[CHANNELS], dbias_host[CHANNELS];
  const float alpha = 1.0f, beta = 0.0f;
  const double epsilon = 0.015625;

  cudnnHandle_t handle;
  cudnnTensorDescriptor_t x_desc, y_desc, dy_desc, dx_desc;
  cudnnTensorDescriptor_t scale_bias_desc, mean_var_desc;
  cudnnTensorDescriptor_t pa_scale_bias_desc, pa_mean_var_desc;
  DNN(cudnnCreate(&handle));
  DNN(cudnnCreateTensorDescriptor(&x_desc));
  DNN(cudnnCreateTensorDescriptor(&y_desc));
  DNN(cudnnCreateTensorDescriptor(&dy_desc));
  DNN(cudnnCreateTensorDescriptor(&dx_desc));
  DNN(cudnnCreateTensorDescriptor(&scale_bias_desc));
  DNN(cudnnCreateTensorDescriptor(&mean_var_desc));
  DNN(cudnnCreateTensorDescriptor(&pa_scale_bias_desc));
  DNN(cudnnCreateTensorDescriptor(&pa_mean_var_desc));
  DNN(cudnnSetTensor4dDescriptor(x_desc, CUDNN_TENSOR_NCHW,
      CUDNN_DATA_FLOAT, 1, CHANNELS, 2, 2));
  DNN(cudnnSetTensor4dDescriptor(y_desc, CUDNN_TENSOR_NCHW,
      CUDNN_DATA_FLOAT, 1, CHANNELS, 2, 2));
  DNN(cudnnSetTensor4dDescriptor(dy_desc, CUDNN_TENSOR_NCHW,
      CUDNN_DATA_FLOAT, 1, CHANNELS, 2, 2));
  DNN(cudnnSetTensor4dDescriptor(dx_desc, CUDNN_TENSOR_NCHW,
      CUDNN_DATA_FLOAT, 1, CHANNELS, 2, 2));
  DNN(cudnnSetTensor4dDescriptor(scale_bias_desc, CUDNN_TENSOR_NCHW,
      CUDNN_DATA_FLOAT, 1, CHANNELS, 1, 1));
  DNN(cudnnSetTensor4dDescriptor(mean_var_desc, CUDNN_TENSOR_NCHW,
      CUDNN_DATA_FLOAT, 1, CHANNELS, 1, 1));
  DNN(cudnnSetTensor4dDescriptor(pa_scale_bias_desc, CUDNN_TENSOR_NCHW,
      CUDNN_DATA_FLOAT, 1, CHANNELS, 2, 2));
  DNN(cudnnSetTensor4dDescriptor(pa_mean_var_desc, CUDNN_TENSOR_NCHW,
      CUDNN_DATA_FLOAT, 1, CHANNELS, 2, 2));

  size_t forward_workspace = (size_t)-1;
  size_t backward_workspace = (size_t)-1;
  size_t reserve_space = (size_t)-1;
  DNN(cudnnGetNormalizationForwardTrainingWorkspaceSize(handle,
      CUDNN_NORM_PER_CHANNEL, CUDNN_NORM_OPS_NORM,
      CUDNN_NORM_ALGO_STANDARD, x_desc, NULL, y_desc, scale_bias_desc, NULL,
      mean_var_desc, &forward_workspace, 1));
  DNN(cudnnGetNormalizationBackwardWorkspaceSize(handle,
      CUDNN_NORM_PER_CHANNEL, CUDNN_NORM_OPS_NORM,
      CUDNN_NORM_ALGO_STANDARD, x_desc, NULL, dy_desc, NULL, dx_desc,
      scale_bias_desc, NULL, mean_var_desc, &backward_workspace, 1));
  DNN(cudnnGetNormalizationTrainingReserveSpaceSize(handle,
      CUDNN_NORM_PER_CHANNEL, CUDNN_NORM_OPS_NORM,
      CUDNN_NORM_ALGO_STANDARD, NULL, x_desc, &reserve_space, 1));
  REQUIRE(forward_workspace == 0 && backward_workspace == 0 && reserve_space == 0);
  REQUIRE(cudnnGetNormalizationForwardTrainingWorkspaceSize(handle,
      CUDNN_NORM_PER_CHANNEL, CUDNN_NORM_OPS_NORM,
      CUDNN_NORM_ALGO_PERSIST, x_desc, NULL, y_desc, scale_bias_desc, NULL,
      mean_var_desc, &forward_workspace, 1) == CUDNN_STATUS_NOT_SUPPORTED);
  REQUIRE(cudnnGetNormalizationTrainingReserveSpaceSize(handle,
      CUDNN_NORM_PER_CHANNEL, CUDNN_NORM_OPS_NORM_ACTIVATION,
      CUDNN_NORM_ALGO_STANDARD, NULL, x_desc, &reserve_space, 1)
      == CUDNN_STATUS_NOT_SUPPORTED);
  DNN(cudnnGetNormalizationForwardTrainingWorkspaceSize(handle,
      CUDNN_NORM_PER_ACTIVATION, CUDNN_NORM_OPS_NORM,
      CUDNN_NORM_ALGO_STANDARD, x_desc, NULL, y_desc, pa_scale_bias_desc,
      NULL, pa_mean_var_desc, &forward_workspace, 1));
  REQUIRE(forward_workspace == 0);

  float *x, *dy, *scale, *bias, *estimated_mean, *estimated_variance;
  float *inference, *training, *running_mean, *running_variance;
  float *saved_mean, *saved_inverse, *dx, *dscale, *dbias;
  float *pa_scale, *pa_bias, *pa_mean, *pa_variance, *pa_inference;
  CUDA(cudaMalloc((void **)&x, sizeof(x_host)));
  CUDA(cudaMalloc((void **)&dy, sizeof(dy_host)));
  CUDA(cudaMalloc((void **)&scale, sizeof(scale_host)));
  CUDA(cudaMalloc((void **)&bias, sizeof(bias_host)));
  CUDA(cudaMalloc((void **)&estimated_mean, sizeof(mean_host)));
  CUDA(cudaMalloc((void **)&estimated_variance, sizeof(variance_host)));
  CUDA(cudaMalloc((void **)&inference, sizeof(inference_host)));
  CUDA(cudaMalloc((void **)&training, sizeof(training_host)));
  CUDA(cudaMalloc((void **)&running_mean, sizeof(running_mean_host)));
  CUDA(cudaMalloc((void **)&running_variance, sizeof(running_variance_host)));
  CUDA(cudaMalloc((void **)&saved_mean, sizeof(saved_mean_host)));
  CUDA(cudaMalloc((void **)&saved_inverse, sizeof(saved_inverse_host)));
  CUDA(cudaMalloc((void **)&dx, sizeof(dx_host)));
  CUDA(cudaMalloc((void **)&dscale, sizeof(dscale_host)));
  CUDA(cudaMalloc((void **)&dbias, sizeof(dbias_host)));
  CUDA(cudaMalloc((void **)&pa_scale, sizeof(pa_scale_host)));
  CUDA(cudaMalloc((void **)&pa_bias, sizeof(pa_bias_host)));
  CUDA(cudaMalloc((void **)&pa_mean, sizeof(pa_mean_host)));
  CUDA(cudaMalloc((void **)&pa_variance, sizeof(pa_variance_host)));
  CUDA(cudaMalloc((void **)&pa_inference, sizeof(pa_inference_host)));
  for (int i = 0; i < ELEMENTS; ++i) {
    pa_scale_host[i] = 0.5f + 0.125f * i;
    pa_bias_host[i] = -0.25f + 0.0625f * i;
    pa_mean_host[i] = -0.5f + 0.25f * i;
    pa_variance_host[i] = 0.5f + 0.125f * i;
  }
  CUDA(cudaMemcpy(x, x_host, sizeof(x_host), cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(dy, dy_host, sizeof(dy_host), cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(scale, scale_host, sizeof(scale_host), cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(bias, bias_host, sizeof(bias_host), cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(estimated_mean, mean_host, sizeof(mean_host), cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(estimated_variance, variance_host, sizeof(variance_host), cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(pa_scale, pa_scale_host, sizeof(pa_scale_host), cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(pa_bias, pa_bias_host, sizeof(pa_bias_host), cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(pa_mean, pa_mean_host, sizeof(pa_mean_host), cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(pa_variance, pa_variance_host, sizeof(pa_variance_host), cudaMemcpyHostToDevice));
  CUDA(cudaMemset(inference, 0, sizeof(inference_host)));
  CUDA(cudaMemset(training, 0, sizeof(training_host)));
  CUDA(cudaMemset(running_mean, 0, sizeof(running_mean_host)));
  CUDA(cudaMemset(running_variance, 0, sizeof(running_variance_host)));
  CUDA(cudaMemset(saved_mean, 0, sizeof(saved_mean_host)));
  CUDA(cudaMemset(saved_inverse, 0, sizeof(saved_inverse_host)));
  CUDA(cudaMemset(dx, 0, sizeof(dx_host)));
  CUDA(cudaMemset(dscale, 0, sizeof(dscale_host)));
  CUDA(cudaMemset(dbias, 0, sizeof(dbias_host)));
  CUDA(cudaMemset(pa_inference, 0, sizeof(pa_inference_host)));

  DNN(cudnnNormalizationForwardInference(handle, CUDNN_NORM_PER_CHANNEL,
      CUDNN_NORM_OPS_NORM, CUDNN_NORM_ALGO_STANDARD, &alpha, &beta,
      x_desc, x, scale_bias_desc, scale, bias, mean_var_desc,
      estimated_mean, estimated_variance, NULL, NULL, NULL, y_desc,
      inference, epsilon, 1));
  CUDA(cudaDeviceSynchronize());
  CUDA(cudaMemcpy(inference_host, inference, sizeof(inference_host), cudaMemcpyDeviceToHost));
  float expected_inference[ELEMENTS];
  for (int c = 0; c < CHANNELS; ++c)
    for (int i = 0; i < SAMPLES_PER_CHANNEL; ++i) {
      const int index = c * SAMPLES_PER_CHANNEL + i;
      expected_inference[index] = scale_host[c] *
          (x_host[index] - mean_host[c]) /
          sqrtf(variance_host[c] + (float)epsilon) + bias_host[c];
    }
  check_close("inference", inference_host, expected_inference, ELEMENTS);

  DNN(cudnnNormalizationForwardInference(handle, CUDNN_NORM_PER_ACTIVATION,
      CUDNN_NORM_OPS_NORM, CUDNN_NORM_ALGO_STANDARD, &alpha, &beta,
      x_desc, x, pa_scale_bias_desc, pa_scale, pa_bias, pa_mean_var_desc,
      pa_mean, pa_variance, NULL, NULL, NULL, y_desc, pa_inference,
      epsilon, 1));
  CUDA(cudaDeviceSynchronize());
  CUDA(cudaMemcpy(pa_inference_host, pa_inference, sizeof(pa_inference_host), cudaMemcpyDeviceToHost));
  float expected_pa_inference[ELEMENTS];
  for (int i = 0; i < ELEMENTS; ++i)
    expected_pa_inference[i] = pa_scale_host[i] *
        (x_host[i] - pa_mean_host[i]) /
        sqrtf(pa_variance_host[i] + (float)epsilon) + pa_bias_host[i];
  check_close("per-activation inference", pa_inference_host,
              expected_pa_inference, ELEMENTS);

  DNN(cudnnNormalizationForwardTraining(handle, CUDNN_NORM_PER_CHANNEL,
      CUDNN_NORM_OPS_NORM, CUDNN_NORM_ALGO_STANDARD, &alpha, &beta,
      x_desc, x, scale_bias_desc, scale, bias, 1.0, mean_var_desc,
      running_mean, running_variance, epsilon, saved_mean, saved_inverse,
      NULL, NULL, NULL, y_desc, training, NULL, 0, NULL, 0, 1));
  CUDA(cudaDeviceSynchronize());
  CUDA(cudaMemcpy(training_host, training, sizeof(training_host), cudaMemcpyDeviceToHost));
  CUDA(cudaMemcpy(running_mean_host, running_mean, sizeof(running_mean_host), cudaMemcpyDeviceToHost));
  CUDA(cudaMemcpy(running_variance_host, running_variance, sizeof(running_variance_host), cudaMemcpyDeviceToHost));
  CUDA(cudaMemcpy(saved_mean_host, saved_mean, sizeof(saved_mean_host), cudaMemcpyDeviceToHost));
  CUDA(cudaMemcpy(saved_inverse_host, saved_inverse, sizeof(saved_inverse_host), cudaMemcpyDeviceToHost));

  float expected_training[ELEMENTS], expected_mean[CHANNELS];
  float expected_inverse[CHANNELS], expected_variance[CHANNELS];
  for (int c = 0; c < CHANNELS; ++c) {
    double mean = 0.0, variance = 0.0;
    for (int i = 0; i < SAMPLES_PER_CHANNEL; ++i)
      mean += x_host[c * SAMPLES_PER_CHANNEL + i] / SAMPLES_PER_CHANNEL;
    for (int i = 0; i < SAMPLES_PER_CHANNEL; ++i) {
      const double delta = x_host[c * SAMPLES_PER_CHANNEL + i] - mean;
      variance += delta * delta / SAMPLES_PER_CHANNEL;
    }
    const double inverse = 1.0 / sqrt(variance + epsilon);
    expected_mean[c] = (float)mean;
    expected_inverse[c] = (float)inverse;
    expected_variance[c] = (float)(variance * SAMPLES_PER_CHANNEL /
                                   (SAMPLES_PER_CHANNEL - 1));
    for (int i = 0; i < SAMPLES_PER_CHANNEL; ++i) {
      const int index = c * SAMPLES_PER_CHANNEL + i;
      expected_training[index] = (float)(scale_host[c] *
          (x_host[index] - mean) * inverse + bias_host[c]);
    }
  }
  check_close("training", training_host, expected_training, ELEMENTS);
  check_close("running mean", running_mean_host, expected_mean, CHANNELS);
  check_close("running variance", running_variance_host, expected_variance, CHANNELS);
  check_close("saved mean", saved_mean_host, expected_mean, CHANNELS);
  check_close("saved inverse", saved_inverse_host, expected_inverse, CHANNELS);

  DNN(cudnnNormalizationBackward(handle, CUDNN_NORM_PER_CHANNEL,
      CUDNN_NORM_OPS_NORM, CUDNN_NORM_ALGO_STANDARD,
      &alpha, &beta, &alpha, &beta, x_desc, x, NULL, NULL, dy_desc, dy,
      NULL, NULL, dx_desc, dx, scale_bias_desc, scale, NULL, dscale, dbias,
      epsilon, mean_var_desc, saved_mean, saved_inverse,
      NULL, NULL, 0, NULL, 0, 1));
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
  puts("PASS cuDNN Legacy Normalization BN-equivalent CPU reference");

  CUDA(cudaFree(x));
  CUDA(cudaFree(dy));
  CUDA(cudaFree(scale));
  CUDA(cudaFree(bias));
  CUDA(cudaFree(estimated_mean));
  CUDA(cudaFree(estimated_variance));
  CUDA(cudaFree(inference));
  CUDA(cudaFree(training));
  CUDA(cudaFree(running_mean));
  CUDA(cudaFree(running_variance));
  CUDA(cudaFree(saved_mean));
  CUDA(cudaFree(saved_inverse));
  CUDA(cudaFree(dx));
  CUDA(cudaFree(dscale));
  CUDA(cudaFree(dbias));
  CUDA(cudaFree(pa_scale));
  CUDA(cudaFree(pa_bias));
  CUDA(cudaFree(pa_mean));
  CUDA(cudaFree(pa_variance));
  CUDA(cudaFree(pa_inference));
  DNN(cudnnDestroyTensorDescriptor(mean_var_desc));
  DNN(cudnnDestroyTensorDescriptor(scale_bias_desc));
  DNN(cudnnDestroyTensorDescriptor(pa_mean_var_desc));
  DNN(cudnnDestroyTensorDescriptor(pa_scale_bias_desc));
  DNN(cudnnDestroyTensorDescriptor(dx_desc));
  DNN(cudnnDestroyTensorDescriptor(dy_desc));
  DNN(cudnnDestroyTensorDescriptor(y_desc));
  DNN(cudnnDestroyTensorDescriptor(x_desc));
  DNN(cudnnDestroy(handle));
  run_rank5();
  return 0;
}
