#include "cuda_runtime_api.h"
#include "cudnn.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

enum { kN = 2, kC = 2, kH = 2, kW = 3, kOutputStorage = 31 };
static const int kADims[4] = {1, kC, 1, kW};
static const int kAStrides[4] = {8, 3, 3, 1};
static const int kYDims[4] = {kN, kC, kH, kW};
static const int kYStrides[4] = {16, 8, 4, 1};
static const float kGuard = -9127.5f;

#define CHECK_CUDA(call)                                                       \
  do {                                                                         \
    cudaError_t error_ = (call);                                               \
    if (error_ != cudaSuccess) {                                               \
      fprintf(stderr, "%s failed: %s (%d)\n", #call,                       \
              cudaGetErrorString(error_), (int)error_);                        \
      goto cleanup;                                                            \
    }                                                                          \
  } while (0)

#define CHECK_CUDNN(call)                                                      \
  do {                                                                         \
    cudnnStatus_t status_ = (call);                                            \
    if (status_ != CUDNN_STATUS_SUCCESS) {                                     \
      fprintf(stderr, "%s failed: %s (%d)\n", #call,                       \
              cudnnGetErrorString(status_), (int)status_);                     \
      goto cleanup;                                                            \
    }                                                                          \
  } while (0)

static size_t offset4(const int strides[4], int n, int c, int h, int w) {
  return (size_t)n * (size_t)strides[0] + (size_t)c * (size_t)strides[1] +
         (size_t)h * (size_t)strides[2] + (size_t)w * (size_t)strides[3];
}

static int compare_value(float actual, float expected) {
  if (isnan(expected))
    return isnan(actual);
  if (isinf(expected))
    return actual == expected;
  return isfinite(actual) && fabsf(actual - expected) <= 1.0e-6f;
}

static int make_tensor(cudnnTensorDescriptor_t *descriptor, int rank,
                       const int *dimensions, const int *strides,
                       cudnnDataType_t data_type) {
  return cudnnCreateTensorDescriptor(descriptor) == CUDNN_STATUS_SUCCESS &&
         cudnnSetTensorNdDescriptor(*descriptor, data_type, rank, dimensions,
                                    strides) == CUDNN_STATUS_SUCCESS;
}

static int check_storage(const float actual[kOutputStorage],
                         const float expected[kOutputStorage],
                         const char *operation) {
  for (size_t i = 0; i < kOutputStorage; ++i) {
    if (!compare_value(actual[i], expected[i])) {
      fprintf(stderr, "%s mismatch at storage offset %zu: %.9g != %.9g\n",
              operation, i, actual[i], expected[i]);
      return 0;
    }
  }
  printf("PASS %s\n", operation);
  return 1;
}

int main(void) {
  cudnnHandle_t handle = NULL;
  cudnnTensorDescriptor_t a_desc = NULL, y_desc = NULL, unsupported_desc = NULL;
  cudaStream_t stream = NULL;
  float *device_a = NULL, *device_y = NULL;
  const float host_a[6] = {1.0f, 2.0f, INFINITY, 4.0f, 5.0f, 6.0f};
  float host_y[kOutputStorage], expected[kOutputStorage];
  float actual[kOutputStorage];
  int passed = 0;
  int runtime_version = 0;
  const float add_alpha = 2.0f, add_beta_zero = 0.0f;
  const float add_beta = -0.25f, add_alpha_scaled = 0.5f;
  const float scale_alpha = -2.0f, set_value = 3.25f;

  if (cudaRuntimeGetVersion(&runtime_version) != cudaSuccess ||
      runtime_version <= 0 || cudnnGetCudartVersion() != (size_t)runtime_version) {
    fprintf(stderr, "cudnnGetCudartVersion does not match CUDA Runtime ABI\n");
    goto cleanup;
  }
  printf("PASS cudnnGetCudartVersion=%d\n", runtime_version);
  CHECK_CUDNN(cudnnCreate(&handle));
  if (!make_tensor(&a_desc, 4, kADims, kAStrides, CUDNN_DATA_FLOAT) ||
      !make_tensor(&y_desc, 4, kYDims, kYStrides, CUDNN_DATA_FLOAT) ||
      !make_tensor(&unsupported_desc, 4, kYDims, kYStrides, CUDNN_DATA_HALF))
    goto cleanup;

  if (cudnnAddTensor(handle, NULL, a_desc, NULL, &add_beta_zero, y_desc, NULL) !=
          CUDNN_STATUS_BAD_PARAM ||
      cudnnScaleTensor(handle, y_desc, NULL, &scale_alpha) !=
          CUDNN_STATUS_BAD_PARAM ||
      cudnnSetTensor(handle, y_desc, NULL, &set_value) != CUDNN_STATUS_BAD_PARAM ||
      cudnnScaleTensor(handle, unsupported_desc, &host_y[0], &scale_alpha) !=
          CUDNN_STATUS_NOT_SUPPORTED ||
      cudnnAddTensor(handle, &add_alpha, unsupported_desc, &host_a[0],
                     &add_beta_zero, y_desc, &host_y[0]) !=
          CUDNN_STATUS_NOT_SUPPORTED ||
      cudnnSetTensor(handle, unsupported_desc, &host_y[0], &set_value) !=
          CUDNN_STATUS_NOT_SUPPORTED)
    goto cleanup;

  CHECK_CUDA(cudaStreamCreate(&stream));
  CHECK_CUDNN(cudnnSetStream(handle, stream));
  CHECK_CUDA(cudaMalloc((void **)&device_a, sizeof(host_a)));
  CHECK_CUDA(cudaMalloc((void **)&device_y, sizeof(host_y)));
  CHECK_CUDA(cudaMemcpyAsync(device_a, host_a, sizeof(host_a),
                             cudaMemcpyHostToDevice, stream));

  for (size_t i = 0; i < kOutputStorage; ++i)
    host_y[i] = expected[i] = NAN;
  for (int n = 0; n < kN; ++n)
    for (int c = 0; c < kC; ++c)
      for (int h = 0; h < kH; ++h)
        for (int w = 0; w < kW; ++w) {
          const size_t ai = offset4(kAStrides, 0, c, 0, w);
          const size_t yi = offset4(kYStrides, n, c, h, w);
          expected[yi] = add_alpha * host_a[ai];
        }
  CHECK_CUDA(cudaMemcpyAsync(device_y, host_y, sizeof(host_y),
                             cudaMemcpyHostToDevice, stream));
  CHECK_CUDNN(cudnnAddTensor(handle, &add_alpha, a_desc, device_a,
                             &add_beta_zero, y_desc, device_y));
  CHECK_CUDA(cudaMemcpyAsync(actual, device_y, sizeof(actual),
                             cudaMemcpyDeviceToHost, stream));
  CHECK_CUDA(cudaStreamSynchronize(stream));
  if (!check_storage(actual, expected, "cudnnAddTensor beta=0 ignores old C"))
    goto cleanup;

  for (size_t i = 0; i < kOutputStorage; ++i)
    host_y[i] = expected[i] = kGuard;
  for (int n = 0; n < kN; ++n)
    for (int c = 0; c < kC; ++c)
      for (int h = 0; h < kH; ++h)
        for (int w = 0; w < kW; ++w) {
          const size_t ai = offset4(kAStrides, 0, c, 0, w);
          const size_t yi = offset4(kYStrides, n, c, h, w);
          const float old = 0.5f + (float)yi * 0.125f;
          host_y[yi] = old;
          expected[yi] = add_alpha_scaled * host_a[ai] + add_beta * old;
        }
  CHECK_CUDA(cudaMemcpyAsync(device_y, host_y, sizeof(host_y),
                             cudaMemcpyHostToDevice, stream));
  CHECK_CUDNN(cudnnAddTensor(handle, &add_alpha_scaled, a_desc, device_a,
                             &add_beta, y_desc, device_y));
  CHECK_CUDA(cudaMemcpyAsync(actual, device_y, sizeof(actual),
                             cudaMemcpyDeviceToHost, stream));
  CHECK_CUDA(cudaStreamSynchronize(stream));
  if (!check_storage(actual, expected, "cudnnAddTensor broadcast with beta"))
    goto cleanup;

  for (int n = 0; n < kN; ++n)
    for (int c = 0; c < kC; ++c)
      for (int h = 0; h < kH; ++h)
        for (int w = 0; w < kW; ++w) {
          const size_t yi = offset4(kYStrides, n, c, h, w);
          expected[yi] *= scale_alpha;
        }
  CHECK_CUDNN(cudnnScaleTensor(handle, y_desc, device_y, &scale_alpha));
  CHECK_CUDA(cudaMemcpyAsync(actual, device_y, sizeof(actual),
                             cudaMemcpyDeviceToHost, stream));
  CHECK_CUDA(cudaStreamSynchronize(stream));
  if (!check_storage(actual, expected, "cudnnScaleTensor in place"))
    goto cleanup;

  for (size_t i = 0; i < kOutputStorage; ++i)
    expected[i] = kGuard;
  for (int n = 0; n < kN; ++n)
    for (int c = 0; c < kC; ++c)
      for (int h = 0; h < kH; ++h)
        for (int w = 0; w < kW; ++w)
          expected[offset4(kYStrides, n, c, h, w)] = set_value;
  CHECK_CUDNN(cudnnSetTensor(handle, y_desc, device_y, &set_value));
  CHECK_CUDA(cudaMemcpyAsync(actual, device_y, sizeof(actual),
                             cudaMemcpyDeviceToHost, stream));
  CHECK_CUDA(cudaStreamSynchronize(stream));
  if (!check_storage(actual, expected, "cudnnSetTensor pitched FP32"))
    goto cleanup;

  passed = 1;
cleanup:
  if (device_y)
    cudaFree(device_y);
  if (device_a)
    cudaFree(device_a);
  if (stream)
    cudaStreamDestroy(stream);
  if (unsupported_desc)
    cudnnDestroyTensorDescriptor(unsupported_desc);
  if (y_desc)
    cudnnDestroyTensorDescriptor(y_desc);
  if (a_desc)
    cudnnDestroyTensorDescriptor(a_desc);
  if (handle && cudnnDestroy(handle) != CUDNN_STATUS_SUCCESS)
    passed = 0;
  return passed ? 0 : 1;
}
