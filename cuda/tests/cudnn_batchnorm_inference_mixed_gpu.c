#include <cudnn.h>
#include <cuda_runtime_api.h>

#include "cudnn_batchnorm_inference_mixed_oracle.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { N = 2, C = 2, H = 2, W = 3, MAX_SPAN = 96, GUARD_BYTES = 2 };
static const float kAlpha = 1.25f;
static const float kBeta = -0.25f;
static const double kEpsilon = 0.125;

static void require_cuda(cudaError_t status, const char *call) {
  if (status != cudaSuccess) {
    fprintf(stderr, "%s failed: %s (%d)\n", call,
            cudaGetErrorString(status), (int)status);
    exit(1);
  }
}

static void require_cudnn(cudnnStatus_t status, const char *call) {
  if (status != CUDNN_STATUS_SUCCESS) {
    fprintf(stderr, "%s failed with cuDNN status %d\n", call, (int)status);
    exit(1);
  }
}

#define CUDA(call) require_cuda((call), #call)
#define CUDNN(call) require_cudnn((call), #call)

static size_t span_elements(const uint32_t strides[4], size_t n, size_t c,
                            size_t h, size_t w) {
  return (n - 1) * strides[0] + (c - 1) * strides[1] +
         (h - 1) * strides[2] + (w - 1) * strides[3] + 1;
}

static void set_tensor(cudnnTensorDescriptor_t descriptor,
                       cudnnDataType_t type, int n, int c, int h, int w,
                       const uint32_t strides[4]) {
  CUDNN(cudnnSetTensor4dDescriptorEx(descriptor, type, n, c, h, w,
      (int)strides[0], (int)strides[1], (int)strides[2], (int)strides[3]));
}

static void mark_valid(uint8_t *mask, size_t span, const uint32_t strides[4]) {
  for (size_t n = 0; n < N; ++n)
    for (size_t c = 0; c < C; ++c)
      for (size_t h = 0; h < H; ++h)
        for (size_t w = 0; w < W; ++w) {
          const size_t element =
              cudnn_bn_inference_offset(strides, n, c, h, w);
          if (element >= span) {
            fprintf(stderr, "internal stride span error\n");
            exit(1);
          }
          mask[element] = 1;
        }
}

static void check_output(cudnnDataType_t type, const uint8_t *actual,
                        const uint8_t *expected, size_t span,
                        const uint32_t strides[4], const char *name) {
  const size_t allocation_bytes = span * sizeof(uint16_t) + 2 * GUARD_BYTES;
  const uint8_t *actual_data = actual + GUARD_BYTES;
  const uint8_t *expected_data = expected + GUARD_BYTES;
  uint8_t valid[MAX_SPAN] = {0};
  mark_valid(valid, span, strides);
  const float tolerance = type == CUDNN_DATA_HALF ? 0.004f : 0.025f;
  for (size_t element = 0; element < span; ++element) {
    if (!valid[element]) {
      if (memcmp(actual_data + element * sizeof(uint16_t),
                 expected_data + element * sizeof(uint16_t),
                 sizeof(uint16_t)) != 0) {
        fprintf(stderr, "%s wrote padding at element %zu\n", name, element);
        exit(1);
      }
      continue;
    }
    uint16_t actual_bits, expected_bits;
    memcpy(&actual_bits, actual_data + element * sizeof(uint16_t), sizeof(actual_bits));
    memcpy(&expected_bits, expected_data + element * sizeof(uint16_t), sizeof(expected_bits));
    const float got = cudnn_test_decode16(type, actual_bits);
    const float want = cudnn_test_decode16(type, expected_bits);
    if (!(fabsf(got - want) <= tolerance * fmaxf(1.0f, fabsf(want)))) {
      fprintf(stderr, "%s[%zu]: got %.8g expected %.8g\n", name, element,
              got, want);
      exit(1);
    }
  }
  if (actual[0] != 0xa5 || actual[1] != 0xa5 ||
      actual[allocation_bytes - 2] != 0xa5 ||
      actual[allocation_bytes - 1] != 0xa5) {
    fprintf(stderr, "%s damaged its two-byte guards\n", name);
    exit(1);
  }
}

static void run_case(cudnnHandle_t handle, cudnnDataType_t type,
                     cudnnBatchNormMode_t mode, int in_place) {
  const uint32_t x_stride[4] = {40, 16, 5, 1};
  const uint32_t output_stride[4] = {44, 18, 5, 1};
  const uint32_t spatial_parameter_stride[4] = {8, 2, 1, 1};
  const uint32_t activation_parameter_stride[4] = {20, 10, 4, 1};
  const int per_activation = mode == CUDNN_BATCHNORM_PER_ACTIVATION;
  const uint32_t *parameter_stride = per_activation
      ? activation_parameter_stride : spatial_parameter_stride;
  const uint32_t *y_stride = in_place ? x_stride : output_stride;
  const size_t x_span = span_elements(x_stride, N, C, H, W);
  const size_t y_span = span_elements(y_stride, N, C, H, W);
  const size_t parameter_span = per_activation
      ? span_elements(parameter_stride, 1, C, H, W)
      : span_elements(parameter_stride, 1, C, 1, 1);
  const size_t x_bytes = x_span * sizeof(uint16_t);
  const size_t y_bytes = y_span * sizeof(uint16_t);
  const size_t x_allocation_bytes = x_bytes + 2 * GUARD_BYTES;
  const size_t y_allocation_bytes = y_bytes + 2 * GUARD_BYTES;
  const size_t parameter_element_bytes =
      type == CUDNN_DATA_BFLOAT16 ? sizeof(uint16_t) : sizeof(float);
  const size_t parameter_bytes = parameter_span * parameter_element_bytes;
  const cudnnDataType_t parameter_type = type == CUDNN_DATA_BFLOAT16
      ? CUDNN_DATA_BFLOAT16 : CUDNN_DATA_FLOAT;
  const float alpha = kAlpha, beta = kBeta;

  uint8_t *x_host = malloc(x_allocation_bytes);
  uint8_t *y_host = malloc(y_allocation_bytes);
  uint8_t *expected_host = malloc((in_place ? x_allocation_bytes : y_allocation_bytes));
  uint8_t *actual_host = malloc((in_place ? x_allocation_bytes : y_allocation_bytes));
  if (!x_host || !y_host || !expected_host || !actual_host) {
    fprintf(stderr, "host allocation failed\n");
    exit(1);
  }
  memset(x_host, 0xa5, x_allocation_bytes);
  memset(y_host, 0xa5, y_allocation_bytes);
  uint16_t *x_values = (uint16_t *)(x_host + GUARD_BYTES);
  uint16_t *y_values = (uint16_t *)(y_host + GUARD_BYTES);
  for (size_t n = 0; n < N; ++n)
    for (size_t c = 0; c < C; ++c)
      for (size_t h = 0; h < H; ++h)
        for (size_t w = 0; w < W; ++w) {
          const size_t xi = cudnn_bn_inference_offset(x_stride, n, c, h, w);
          const size_t yi = cudnn_bn_inference_offset(y_stride, n, c, h, w);
          x_values[xi] = cudnn_test_encode16(type,
              -1.25f + (float)(n * 7 + c * 3 + h * 2 + w) * 0.19f);
          y_values[yi] = cudnn_test_encode16(type,
              0.2f - (float)(n * 3 + c + h + w) * 0.04f);
        }

  float scale_f32[MAX_SPAN], bias_f32[MAX_SPAN];
  float mean_f32[MAX_SPAN], variance_f32[MAX_SPAN];
  uint16_t scale_16[MAX_SPAN], bias_16[MAX_SPAN];
  uint16_t mean_16[MAX_SPAN], variance_16[MAX_SPAN];
  memset(scale_f32, 0, sizeof(scale_f32));
  memset(bias_f32, 0, sizeof(bias_f32));
  memset(mean_f32, 0, sizeof(mean_f32));
  memset(variance_f32, 0, sizeof(variance_f32));
  memset(scale_16, 0, sizeof(scale_16));
  memset(bias_16, 0, sizeof(bias_16));
  memset(mean_16, 0, sizeof(mean_16));
  memset(variance_16, 0, sizeof(variance_16));
  for (size_t c = 0; c < C; ++c)
    for (size_t h = 0; h < (per_activation ? H : 1); ++h)
      for (size_t w = 0; w < (per_activation ? W : 1); ++w) {
        const size_t pi = c * parameter_stride[1] +
            (per_activation ? h * parameter_stride[2] +
                                  w * parameter_stride[3]
                            : 0);
        const float gamma = 0.75f + (float)(c + h + w) * 0.11f;
        const float offset = -0.2f +
            (float)((int)c - (int)h + (int)w) * 0.07f;
        const float estimated_mean = 0.1f - (float)c * 0.15f +
                                     (float)h * 0.03f - (float)w * 0.02f;
        const float estimated_variance = 0.8f + (float)(c + h + w) * 0.09f;
        if (parameter_type == CUDNN_DATA_FLOAT) {
          scale_f32[pi] = gamma;
          bias_f32[pi] = offset;
          mean_f32[pi] = estimated_mean;
          variance_f32[pi] = estimated_variance;
        } else {
          scale_16[pi] = cudnn_test_encode16(parameter_type, gamma);
          bias_16[pi] = cudnn_test_encode16(parameter_type, offset);
          mean_16[pi] = cudnn_test_encode16(parameter_type, estimated_mean);
          variance_16[pi] = cudnn_test_encode16(parameter_type, estimated_variance);
        }
      }

  const void *scale_host = parameter_type == CUDNN_DATA_FLOAT
      ? (const void *)scale_f32 : (const void *)scale_16;
  const void *bias_host_ptr = parameter_type == CUDNN_DATA_FLOAT
      ? (const void *)bias_f32 : (const void *)bias_16;
  const void *mean_host = parameter_type == CUDNN_DATA_FLOAT
      ? (const void *)mean_f32 : (const void *)mean_16;
  const void *variance_host = parameter_type == CUDNN_DATA_FLOAT
      ? (const void *)variance_f32 : (const void *)variance_16;
  const size_t parameter_capacity = MAX_SPAN * parameter_element_bytes;
  void *x_device_base = NULL, *y_device_base = NULL;
  void *scale_device = NULL, *bias_device = NULL;
  void *mean_device = NULL, *variance_device = NULL;
  CUDA(cudaMalloc(&x_device_base, x_allocation_bytes));
  if (!in_place)
    CUDA(cudaMalloc(&y_device_base, y_allocation_bytes));
  CUDA(cudaMalloc(&scale_device, parameter_capacity));
  CUDA(cudaMalloc(&bias_device, parameter_capacity));
  CUDA(cudaMalloc(&mean_device, parameter_capacity));
  CUDA(cudaMalloc(&variance_device, parameter_capacity));
  CUDA(cudaMemcpy(x_device_base, x_host, x_allocation_bytes,
                  cudaMemcpyHostToDevice));
  if (!in_place)
    CUDA(cudaMemcpy(y_device_base, y_host, y_allocation_bytes,
                    cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(scale_device, scale_host, parameter_bytes,
                  cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(bias_device, bias_host_ptr, parameter_bytes,
                  cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(mean_device, mean_host, parameter_bytes,
                  cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(variance_device, variance_host, parameter_bytes,
                  cudaMemcpyHostToDevice));

  cudnnTensorDescriptor_t x_desc = NULL, y_desc = NULL, parameter_desc = NULL;
  cudnnTensorDescriptor_t mismatch_desc = NULL;
  CUDNN(cudnnCreateTensorDescriptor(&x_desc));
  CUDNN(cudnnCreateTensorDescriptor(&y_desc));
  CUDNN(cudnnCreateTensorDescriptor(&parameter_desc));
  CUDNN(cudnnCreateTensorDescriptor(&mismatch_desc));
  set_tensor(x_desc, type, N, C, H, W, x_stride);
  set_tensor(y_desc, type, N, C, H, W, y_stride);
  set_tensor(parameter_desc, parameter_type, 1, C,
             per_activation ? H : 1, per_activation ? W : 1,
             parameter_stride);
  set_tensor(mismatch_desc, type == CUDNN_DATA_HALF ? CUDNN_DATA_HALF
                                                     : CUDNN_DATA_FLOAT,
             1, C, per_activation ? H : 1, per_activation ? W : 1,
             parameter_stride);

  void *x_device = (uint8_t *)x_device_base + GUARD_BYTES;
  void *y_device = in_place ? x_device : (uint8_t *)y_device_base + GUARD_BYTES;
  cudnnStatus_t rejected = cudnnBatchNormalizationForwardInference(
      handle, mode, &alpha, &beta, x_desc, x_device,
      in_place ? x_desc : y_desc, y_device, mismatch_desc,
      scale_device, bias_device, mean_device, variance_device, kEpsilon);
  if (rejected != CUDNN_STATUS_NOT_SUPPORTED) {
    fprintf(stderr, "unsupported mixed-type descriptor returned %d\n",
            (int)rejected);
    exit(1);
  }
  CUDA(cudaMemcpy(actual_host, in_place ? x_device_base : y_device_base,
      in_place ? x_allocation_bytes : y_allocation_bytes,
      cudaMemcpyDeviceToHost));
  if (memcmp(actual_host, in_place ? x_host : y_host,
             in_place ? x_allocation_bytes : y_allocation_bytes) != 0) {
    fprintf(stderr, "rejected mixed-type call modified its destination\n");
    exit(1);
  }

  uint8_t *expected_host_base = in_place ? x_host : y_host;
  memcpy(expected_host, expected_host_base,
         in_place ? x_allocation_bytes : y_allocation_bytes);
  cudnn_bn_inference_reference(type, parameter_type, N, C, H, W,
      per_activation, x_stride, y_stride, parameter_stride,
      x_host + GUARD_BYTES, expected_host + GUARD_BYTES,
      scale_host, bias_host_ptr, mean_host, variance_host,
      alpha, beta, kEpsilon);
  const size_t allocation_bytes = in_place ? x_allocation_bytes : y_allocation_bytes;
  CUDA(cudaMemcpy(in_place ? x_device_base : y_device_base,
      in_place ? x_host : y_host, allocation_bytes, cudaMemcpyHostToDevice));
  CUDNN(cudnnBatchNormalizationForwardInference(
      handle, mode, &alpha, &beta, x_desc, x_device,
      in_place ? x_desc : y_desc, y_device, parameter_desc,
      scale_device, bias_device, mean_device, variance_device, kEpsilon));
  CUDA(cudaDeviceSynchronize());
  CUDA(cudaMemcpy(actual_host, in_place ? x_device_base : y_device_base,
      allocation_bytes, cudaMemcpyDeviceToHost));
  check_output(type, actual_host, expected_host, in_place ? x_span : y_span,
               y_stride, in_place ? "in-place BatchNorm inference"
                                  : "BatchNorm inference");
  if (!in_place) {
    CUDA(cudaMemcpy(actual_host, x_device_base, x_allocation_bytes,
                    cudaMemcpyDeviceToHost));
    if (memcmp(actual_host, x_host, x_allocation_bytes) != 0) {
      fprintf(stderr, "out-of-place inference modified its input\n");
      exit(1);
    }
  }

  CUDNN(cudnnDestroyTensorDescriptor(mismatch_desc));
  CUDNN(cudnnDestroyTensorDescriptor(parameter_desc));
  CUDNN(cudnnDestroyTensorDescriptor(y_desc));
  CUDNN(cudnnDestroyTensorDescriptor(x_desc));
  CUDA(cudaFree(variance_device));
  CUDA(cudaFree(mean_device));
  CUDA(cudaFree(bias_device));
  CUDA(cudaFree(scale_device));
  if (!in_place)
    CUDA(cudaFree(y_device_base));
  CUDA(cudaFree(x_device_base));
  free(actual_host);
  free(expected_host);
  free(y_host);
  free(x_host);
  printf("PASS cuDNN %s BatchNorm inference mode=%s in_place=%d, CPU oracle and guards\n",
         type == CUDNN_DATA_HALF ? "FP16" : "BF16",
         per_activation ? "per-activation" : "spatial", in_place);
}

int main(void) {
  cudnnHandle_t handle = NULL;
  CUDNN(cudnnCreate(&handle));
  run_case(handle, CUDNN_DATA_HALF, CUDNN_BATCHNORM_SPATIAL, 0);
  run_case(handle, CUDNN_DATA_HALF, CUDNN_BATCHNORM_PER_ACTIVATION, 1);
  run_case(handle, CUDNN_DATA_BFLOAT16, CUDNN_BATCHNORM_SPATIAL, 1);
  run_case(handle, CUDNN_DATA_BFLOAT16, CUDNN_BATCHNORM_PER_ACTIVATION, 0);
  CUDNN(cudnnDestroy(handle));
  return 0;
}
