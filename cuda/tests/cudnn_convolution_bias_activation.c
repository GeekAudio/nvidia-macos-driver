#include <cuda_runtime_api.h>
#include <cudnn.h>

#include <math.h>
#include <stdio.h>
#include <string.h>

#define CHECK_CUDA(expression)                                                 \
  do {                                                                         \
    cudaError_t result_ = (expression);                                        \
    if (result_ != cudaSuccess) {                                              \
      fprintf(stderr, "%s failed: %s (%d)\n", #expression,                    \
              cudaGetErrorString(result_), (int)result_);                      \
      goto cleanup;                                                            \
    }                                                                          \
  } while (0)

#define CHECK_CUDNN(expression)                                                \
  do {                                                                         \
    cudnnStatus_t result_ = (expression);                                      \
    if (result_ != CUDNN_STATUS_SUCCESS) {                                     \
      fprintf(stderr, "%s failed: %s (%d)\n", #expression,                    \
              cudnnGetErrorString(result_), (int)result_);                     \
      goto cleanup;                                                            \
    }                                                                          \
  } while (0)

static int run_case(cudnnHandle_t handle,
                    cudnnTensorDescriptor_t x_desc,
                    cudnnFilterDescriptor_t w_desc,
                    cudnnConvolutionDescriptor_t conv_desc,
                    cudnnTensorDescriptor_t z_desc,
                    cudnnTensorDescriptor_t bias_desc,
                    cudnnActivationDescriptor_t activation_desc,
                    cudnnTensorDescriptor_t y_desc, const float *host_z,
                    const float *expected, const float *host_x,
                    const float *host_w, const float *host_bias,
                    float *device_x, float *device_w, float *device_z,
                    float *device_bias, float *device_y, int in_place) {
  const size_t input_count = 6, output_count = 12;
  float initial_y[12], actual[12];
  for (size_t i = 0; i < output_count; ++i)
    initial_y[i] = -17.0f + (float)i;

  if (cudaMemcpy(device_x, host_x, input_count * sizeof(float),
                 cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaMemcpy(device_w, host_w, 2 * sizeof(float), cudaMemcpyHostToDevice) !=
          cudaSuccess ||
      cudaMemcpy(device_bias, host_bias, 2 * sizeof(float),
                 cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaMemcpy(in_place ? device_y : device_z, host_z,
                 output_count * sizeof(float), cudaMemcpyHostToDevice) !=
          cudaSuccess ||
      (!in_place && cudaMemcpy(device_y, initial_y, sizeof(initial_y),
                               cudaMemcpyHostToDevice) != cudaSuccess)) {
    fprintf(stderr, "input upload failed: %s\n", cudaGetErrorString(cudaGetLastError()));
    return 0;
  }

  const float alpha1 = 0.5f;
  const float alpha2 = 1.5f;
  const void *z = in_place ? (const void *)device_y : (const void *)device_z;
  cudnnStatus_t status = cudnnConvolutionBiasActivationForward(
      handle, &alpha1, x_desc, device_x, w_desc, device_w, conv_desc,
      CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM, NULL, 0, &alpha2, z_desc, z,
      bias_desc, device_bias, activation_desc, y_desc, device_y);
  if (status != CUDNN_STATUS_SUCCESS) {
    fprintf(stderr, "fused forward (%s z) failed: %s (%d)\n",
            in_place ? "in-place" : "separate",
            cudnnGetErrorString(status), (int)status);
    return 0;
  }
  if (cudaDeviceSynchronize() != cudaSuccess ||
      cudaMemcpy(actual, device_y, sizeof(actual), cudaMemcpyDeviceToHost) !=
          cudaSuccess) {
    fprintf(stderr, "fused output download failed: %s\n",
            cudaGetErrorString(cudaGetLastError()));
    return 0;
  }
  for (size_t i = 0; i < output_count; ++i) {
    const float tolerance = 2.0e-5f + 2.0e-5f * fabsf(expected[i]);
    if (fabsf(actual[i] - expected[i]) > tolerance) {
      fprintf(stderr,
              "fused forward (%s z) y[%zu]: expected %.8g, got %.8g\n",
              in_place ? "in-place" : "separate", i, expected[i], actual[i]);
      return 0;
    }
  }
  return 1;
}

int main(void) {
  const float host_x[6] = {-2.0f, -1.0f, 0.5f, 1.5f, -3.0f, 2.0f};
  const float host_w[2] = {2.0f, -1.0f};
  const float host_bias[2] = {0.25f, -0.5f};
  const float host_z[12] = {1.0f, -2.0f, 0.5f, -1.0f, 3.0f, 1.0f,
                            0.5f, 1.0f, -1.0f, 2.0f, -4.0f, 0.25f};
  float expected[12];
  const float alpha1 = 0.5f, alpha2 = 1.5f;
  for (size_t channel = 0; channel < 2; ++channel) {
    for (size_t i = 0; i < 6; ++i) {
      const size_t index = channel * 6 + i;
      float value = alpha1 * host_x[i] * host_w[channel] +
                    alpha2 * host_z[index] + host_bias[channel];
      expected[index] = value > 0.0f ? value : 0.0f;
    }
  }

  cudnnHandle_t handle = NULL;
  cudnnTensorDescriptor_t x_desc = NULL, z_desc = NULL;
  cudnnTensorDescriptor_t bias_desc = NULL, y_desc = NULL;
  cudnnFilterDescriptor_t w_desc = NULL;
  cudnnConvolutionDescriptor_t conv_desc = NULL;
  cudnnActivationDescriptor_t activation_desc = NULL;
  float *device_x = NULL, *device_w = NULL, *device_z = NULL;
  float *device_bias = NULL, *device_y = NULL;
  int passed = 0;

  CHECK_CUDNN(cudnnCreate(&handle));
  CHECK_CUDNN(cudnnCreateTensorDescriptor(&x_desc));
  CHECK_CUDNN(cudnnCreateTensorDescriptor(&z_desc));
  CHECK_CUDNN(cudnnCreateTensorDescriptor(&bias_desc));
  CHECK_CUDNN(cudnnCreateTensorDescriptor(&y_desc));
  CHECK_CUDNN(cudnnCreateFilterDescriptor(&w_desc));
  CHECK_CUDNN(cudnnCreateConvolutionDescriptor(&conv_desc));
  CHECK_CUDNN(cudnnCreateActivationDescriptor(&activation_desc));
  CHECK_CUDNN(cudnnSetTensor4dDescriptor(
      x_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, 1, 1, 2, 3));
  CHECK_CUDNN(cudnnSetTensor4dDescriptor(
      z_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, 1, 2, 2, 3));
  CHECK_CUDNN(cudnnSetTensor4dDescriptor(
      y_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, 1, 2, 2, 3));
  CHECK_CUDNN(cudnnSetTensor4dDescriptor(
      bias_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, 1, 2, 1, 1));
  CHECK_CUDNN(cudnnSetFilter4dDescriptor(
      w_desc, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW, 2, 1, 1, 1));
  CHECK_CUDNN(cudnnSetConvolution2dDescriptor(
      conv_desc, 0, 0, 1, 1, 1, 1, CUDNN_CROSS_CORRELATION,
      CUDNN_DATA_FLOAT));
  CHECK_CUDNN(cudnnSetActivationDescriptor(
      activation_desc, CUDNN_ACTIVATION_RELU, CUDNN_NOT_PROPAGATE_NAN, 0.0));
  CHECK_CUDA(cudaMalloc((void **)&device_x, sizeof(host_x)));
  CHECK_CUDA(cudaMalloc((void **)&device_w, sizeof(host_w)));
  CHECK_CUDA(cudaMalloc((void **)&device_z, sizeof(host_z)));
  CHECK_CUDA(cudaMalloc((void **)&device_bias, sizeof(host_bias)));
  CHECK_CUDA(cudaMalloc((void **)&device_y, sizeof(host_z)));

  if (!run_case(handle, x_desc, w_desc, conv_desc, z_desc, bias_desc,
                activation_desc, y_desc, host_z, expected, host_x, host_w,
                host_bias, device_x, device_w, device_z, device_bias,
                device_y, 0) ||
      !run_case(handle, x_desc, w_desc, conv_desc, z_desc, bias_desc,
                activation_desc, y_desc, host_z, expected, host_x, host_w,
                host_bias, device_x, device_w, device_z, device_bias,
                device_y, 1))
    goto cleanup;

  /* Invalid activation mode must be rejected before changing the destination. */
  {
    const float sentinel[12] = {11.0f, 12.0f, 13.0f, 14.0f, 15.0f, 16.0f,
                                17.0f, 18.0f, 19.0f, 20.0f, 21.0f, 22.0f};
    float after[12];
    CHECK_CUDA(cudaMemcpy(device_y, sentinel, sizeof(sentinel),
                          cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(device_z, host_z, sizeof(host_z),
                          cudaMemcpyHostToDevice));
    CHECK_CUDNN(cudnnSetActivationDescriptor(
        activation_desc, CUDNN_ACTIVATION_SIGMOID,
        CUDNN_NOT_PROPAGATE_NAN, 0.0));
    cudnnStatus_t status = cudnnConvolutionBiasActivationForward(
        handle, &alpha1, x_desc, device_x, w_desc, device_w, conv_desc,
        CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_GEMM, NULL, 0, &alpha2, z_desc,
        device_z, bias_desc, device_bias, activation_desc, y_desc, device_y);
    if (status != CUDNN_STATUS_NOT_SUPPORTED) {
      fprintf(stderr, "unsupported sigmoid activation returned %s (%d)\n",
              cudnnGetErrorString(status), (int)status);
      goto cleanup;
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(after, device_y, sizeof(after),
                          cudaMemcpyDeviceToHost));
    if (memcmp(after, sentinel, sizeof(after)) != 0) {
      fprintf(stderr, "rejected fused call modified the destination\n");
      goto cleanup;
    }
  }

  puts("PASS cuDNN fused convolution+bias+ReLU FP32, separate/in-place z, "
       "and invalid-call no-write preflight");
  passed = 1;
cleanup:
  if (device_y)
    cudaFree(device_y);
  if (device_bias)
    cudaFree(device_bias);
  if (device_z)
    cudaFree(device_z);
  if (device_w)
    cudaFree(device_w);
  if (device_x)
    cudaFree(device_x);
  if (activation_desc)
    cudnnDestroyActivationDescriptor(activation_desc);
  if (conv_desc)
    cudnnDestroyConvolutionDescriptor(conv_desc);
  if (w_desc)
    cudnnDestroyFilterDescriptor(w_desc);
  if (y_desc)
    cudnnDestroyTensorDescriptor(y_desc);
  if (bias_desc)
    cudnnDestroyTensorDescriptor(bias_desc);
  if (z_desc)
    cudnnDestroyTensorDescriptor(z_desc);
  if (x_desc)
    cudnnDestroyTensorDescriptor(x_desc);
  if (handle)
    cudnnDestroy(handle);
  return passed ? 0 : 1;
}
