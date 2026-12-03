#include <cuda_runtime_api.h>
#include <cudnn.h>
#include "cudnn_test_float16.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(CUDNN_STATUS_SUCCESS == 0, "cuDNN status ABI");
_Static_assert(CUDNN_STATUS_BAD_PARAM == 2000, "cuDNN status ABI");

typedef cudnnStatus_t (CUDNNWINAPI *CudnnTransformTensorABI)(
    cudnnHandle_t, const void *, const cudnnTensorDescriptor_t, const void *,
    const void *, const cudnnTensorDescriptor_t, void *);
static CudnnTransformTensorABI const kTransformTensorABI = cudnnTransformTensor;

enum {
  kN = 2,
  kC = 3,
  kH = 2,
  kW = 3,
  kElements = kN * kC * kH * kW,
  kGuardElements = 4,
  kXCount = 54,
  kYCount = 45,
  kSharedCount = 64
};

static const int kDimensions[4] = {kN, kC, kH, kW};
static const int kXStrides[4] = {32, 8, 3, 1};
static const int kYStrides[4] = {24, 1, 12, 3};
static const float kGuardValue = -9876.5f;

typedef struct GuardedTensor {
  uint8_t *device_storage;
  uint8_t *device_data;
  uint8_t *host_storage;
  size_t count;
  size_t width;
  cudnnDataType_t type;
} GuardedTensor;

static size_t offset4(const int strides[4], int n, int c, int h, int w) {
  return (size_t)n * (size_t)strides[0] +
         (size_t)c * (size_t)strides[1] +
         (size_t)h * (size_t)strides[2] +
         (size_t)w * (size_t)strides[3];
}

static size_t tensor_width(cudnnDataType_t type) {
  return type == CUDNN_DATA_FLOAT ? sizeof(float) : sizeof(uint16_t);
}

static float quantize(cudnnDataType_t type, float value) {
  if (type == CUDNN_DATA_FLOAT)
    return value;
  return cudnn_test_decode16(type, cudnn_test_encode16(type, value));
}

static void store_value(uint8_t *destination, cudnnDataType_t type,
                        float value) {
  if (type == CUDNN_DATA_FLOAT) {
    memcpy(destination, &value, sizeof(value));
  } else {
    const uint16_t bits = cudnn_test_encode16(type, value);
    memcpy(destination, &bits, sizeof(bits));
  }
}

static int guarded_create(GuardedTensor *buffer, cudnnDataType_t type,
                          const float *values, size_t count) {
  const size_t width = tensor_width(type);
  const size_t total = count + 2u * kGuardElements;
  memset(buffer, 0, sizeof(*buffer));
  buffer->count = count;
  buffer->width = width;
  buffer->type = type;
  buffer->host_storage = (uint8_t *)malloc(total * width);
  if (!buffer->host_storage)
    return 0;
  for (size_t i = 0; i < total; ++i)
    store_value(buffer->host_storage + i * width, type, kGuardValue);
  for (size_t i = 0; i < count; ++i)
    store_value(buffer->host_storage + (kGuardElements + i) * width, type,
                values[i]);
  if (cudaMalloc((void **)&buffer->device_storage, total * width) != cudaSuccess)
    return 0;
  buffer->device_data = buffer->device_storage + kGuardElements * width;
  return cudaMemcpy(buffer->device_storage, buffer->host_storage, total * width,
                    cudaMemcpyHostToDevice) == cudaSuccess;
}

static int guarded_upload(GuardedTensor *buffer, const float *values) {
  const size_t total = buffer->count + 2u * kGuardElements;
  for (size_t i = 0; i < total; ++i)
    store_value(buffer->host_storage + i * buffer->width, buffer->type,
                kGuardValue);
  for (size_t i = 0; i < buffer->count; ++i)
    store_value(buffer->host_storage + (kGuardElements + i) * buffer->width,
                buffer->type, values[i]);
  return cudaMemcpy(buffer->device_storage, buffer->host_storage,
                    total * buffer->width, cudaMemcpyHostToDevice) == cudaSuccess;
}

static int guarded_read(GuardedTensor *buffer) {
  const size_t total = buffer->count + 2u * kGuardElements;
  return cudaMemcpy(buffer->host_storage, buffer->device_storage,
                    total * buffer->width, cudaMemcpyDeviceToHost) == cudaSuccess;
}

static void guarded_destroy(GuardedTensor *buffer) {
  if (buffer->device_storage)
    (void)cudaFree(buffer->device_storage);
  free(buffer->host_storage);
  memset(buffer, 0, sizeof(*buffer));
}

static int guarded_check(const GuardedTensor *buffer, const char *name) {
  uint8_t expected[sizeof(float)];
  store_value(expected, buffer->type, kGuardValue);
  for (size_t i = 0; i < kGuardElements; ++i) {
    if (memcmp(buffer->host_storage + i * buffer->width, expected,
               buffer->width) != 0 ||
        memcmp(buffer->host_storage +
                   (kGuardElements + buffer->count + i) * buffer->width,
               expected, buffer->width) != 0) {
      fprintf(stderr, "%s guard changed at element %zu\n", name, i);
      return 0;
    }
  }
  return 1;
}

static int guarded_matches(const GuardedTensor *buffer, const float *values,
                           const char *name) {
  uint8_t expected[sizeof(float)];
  for (size_t i = 0; i < buffer->count; ++i) {
    store_value(expected, buffer->type, values[i]);
    if (memcmp(buffer->host_storage + (kGuardElements + i) * buffer->width,
               expected, buffer->width) != 0) {
      fprintf(stderr, "%s differs at physical element %zu\n", name, i);
      return 0;
    }
  }
  return 1;
}

static cudnnStatus_t make_tensor(cudnnTensorDescriptor_t *descriptor,
                                cudnnDataType_t type, const int dimensions[4],
                                const int strides[4]) {
  cudnnStatus_t status = cudnnCreateTensorDescriptor(descriptor);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  return cudnnSetTensorNdDescriptor(*descriptor, type, 4, dimensions, strides);
}

static int run_type_case(cudnnHandle_t handle, cudaStream_t stream,
                         cudnnDataType_t type) {
  cudnnTensorDescriptor_t xd = NULL, yd = NULL;
  GuardedTensor x = {0}, y = {0};
  float x_values[kXCount], y_values[kYCount], expected[kYCount];
  const char *type_name = type == CUDNN_DATA_FLOAT ? "FP32" :
                          type == CUDNN_DATA_HALF ? "FP16" : "BF16";
  const float alpha = -1.25f, beta = 0.375f;
  int passed = 0;

  for (size_t i = 0; i < kXCount; ++i)
    x_values[i] = quantize(type, (float)((int)((i * 7u + 3u) % 17u) - 8) * 0.25f);
  for (size_t i = 0; i < kYCount; ++i) {
    y_values[i] = quantize(type, (float)((int)((i * 5u + 1u) % 13u) - 6) * 0.125f);
    expected[i] = y_values[i];
  }

  if (make_tensor(&xd, type, kDimensions, kXStrides) != CUDNN_STATUS_SUCCESS ||
      make_tensor(&yd, type, kDimensions, kYStrides) != CUDNN_STATUS_SUCCESS) {
    fprintf(stderr, "%s transform descriptor creation failed\n", type_name);
    goto cleanup;
  }
  if (!guarded_create(&x, type, x_values, kXCount) ||
      !guarded_create(&y, type, y_values, kYCount)) {
    fprintf(stderr, "%s transform allocation failed\n", type_name);
    goto cleanup;
  }
  if (cudnnSetStream(handle, stream) != CUDNN_STATUS_SUCCESS)
    goto cleanup;

  for (int n = 0; n < kN; ++n)
    for (int c = 0; c < kC; ++c)
      for (int h = 0; h < kH; ++h)
        for (int w = 0; w < kW; ++w) {
          const size_t x_offset = offset4(kXStrides, n, c, h, w);
          const size_t y_offset = offset4(kYStrides, n, c, h, w);
          expected[y_offset] = quantize(
              type, fmaf(beta, y_values[y_offset], alpha * x_values[x_offset]));
        }

  if (kTransformTensorABI(handle, &alpha, xd, x.device_data, &beta, yd,
                          y.device_data) != CUDNN_STATUS_SUCCESS) {
    fprintf(stderr, "%s transform alpha/beta call failed\n", type_name);
    goto cleanup;
  }
  if (cudaStreamSynchronize(stream) != cudaSuccess || !guarded_read(&x) ||
      !guarded_read(&y) || !guarded_check(&x, "transform source") ||
      !guarded_check(&y, "transform destination") ||
      !guarded_matches(&x, x_values, "transform source") ||
      !guarded_matches(&y, expected, "transform destination"))
    goto cleanup;

  /* beta=0 must overwrite NaN-filled output without reading the old values. */
  for (size_t i = 0; i < kYCount; ++i)
    y_values[i] = NAN;
  if (!guarded_upload(&y, y_values))
    goto cleanup;
  for (size_t i = 0; i < kYCount; ++i)
    expected[i] = quantize(type, NAN);
  const float replace_alpha = 0.625f, replace_beta = 0.0f;
  for (int n = 0; n < kN; ++n)
    for (int c = 0; c < kC; ++c)
      for (int h = 0; h < kH; ++h)
        for (int w = 0; w < kW; ++w) {
          const size_t x_offset = offset4(kXStrides, n, c, h, w);
          const size_t y_offset = offset4(kYStrides, n, c, h, w);
          expected[y_offset] = quantize(type, replace_alpha * x_values[x_offset]);
        }
  if (kTransformTensorABI(handle, &replace_alpha, xd, x.device_data,
                          &replace_beta, yd, y.device_data) !=
          CUDNN_STATUS_SUCCESS ||
      cudaStreamSynchronize(stream) != cudaSuccess || !guarded_read(&y) ||
      !guarded_check(&y, "beta-zero destination") ||
      !guarded_matches(&y, expected, "beta-zero destination"))
    goto cleanup;

  printf("PASS cudnnTransformTensor %s independent strides, alpha/beta, and "
         "beta-zero overwrite\n", type_name);
  passed = 1;
cleanup:
  guarded_destroy(&y);
  guarded_destroy(&x);
  if (yd)
    (void)cudnnDestroyTensorDescriptor(yd);
  if (xd)
    (void)cudnnDestroyTensorDescriptor(xd);
  return passed;
}

static int check_rejections(cudnnHandle_t handle, cudaStream_t stream) {
  cudnnTensorDescriptor_t xd = NULL, yd = NULL, bad_desc = NULL;
  GuardedTensor shared = {0}, destination = {0};
  float shared_values[kSharedCount], destination_values[kYCount];
  const float alpha = 1.0f, beta = 0.0f;
  const cudnnDataType_t type = CUDNN_DATA_HALF;
  const int other_dimensions[4] = {1, kC, kH, kW};
  const int overlapping_strides[4] = {1, 1, 1, 1};
  const int negative_strides[4] = {-32, -8, -3, -1};
  const int large_span_dimensions[4] = {1, 1, 65536, 2};
  const int large_span_strides[4] = {65536, 65536, 32769, 1};
  int passed = 0;

  for (size_t i = 0; i < kSharedCount; ++i)
    shared_values[i] = (float)((int)(i % 11u) - 5) * 0.25f;
  for (size_t i = 0; i < kYCount; ++i)
    destination_values[i] = (float)((int)(i % 9u) - 4) * 0.125f;
  if (make_tensor(&xd, type, kDimensions, kXStrides) != CUDNN_STATUS_SUCCESS ||
      make_tensor(&yd, type, kDimensions, kYStrides) != CUDNN_STATUS_SUCCESS ||
      !guarded_create(&shared, type, shared_values, kSharedCount) ||
      !guarded_create(&destination, type, destination_values, kYCount) ||
      cudnnSetStream(handle, stream) != CUDNN_STATUS_SUCCESS)
    goto cleanup;

  cudnnStatus_t status = kTransformTensorABI(
      handle, &alpha, xd, shared.device_data, &beta, xd, shared.device_data);
  if (status != CUDNN_STATUS_BAD_PARAM) {
    fprintf(stderr, "exact transform alias returned %d\n", (int)status);
    goto cleanup;
  }
  status = kTransformTensorABI(
      handle, &alpha, xd, shared.device_data, &beta, xd,
      shared.device_data + tensor_width(type));
  if (status != CUDNN_STATUS_BAD_PARAM) {
    fprintf(stderr, "partial transform overlap returned %d\n", (int)status);
    goto cleanup;
  }
  status = kTransformTensorABI(
      handle, &alpha, xd, shared.device_data + 1, &beta, yd,
      destination.device_data);
  if (status != CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER) {
    fprintf(stderr, "misaligned transform pointer returned %d\n", (int)status);
    goto cleanup;
  }
  status = kTransformTensorABI(
      handle, &alpha, xd, shared.device_data, &beta, yd,
      destination.device_data + 1);
  if (status != CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER) {
    fprintf(stderr, "misaligned transform destination returned %d\n", (int)status);
    goto cleanup;
  }

  const int mismatched_type = CUDNN_DATA_BFLOAT16;
  if (cudnnCreateTensorDescriptor(&bad_desc) != CUDNN_STATUS_SUCCESS ||
      cudnnSetTensorNdDescriptor(bad_desc, mismatched_type, 4, kDimensions,
                                 kYStrides) != CUDNN_STATUS_SUCCESS)
    goto cleanup;
  status = kTransformTensorABI(handle, &alpha, xd, shared.device_data, &beta,
                               bad_desc, destination.device_data);
  if (status != CUDNN_STATUS_BAD_PARAM) {
    fprintf(stderr, "mismatched transform type returned %d\n", (int)status);
    goto cleanup;
  }
  if (cudnnSetTensorNdDescriptor(bad_desc, type, 4, other_dimensions,
                                 kYStrides) != CUDNN_STATUS_SUCCESS)
    goto cleanup;
  status = kTransformTensorABI(handle, &alpha, xd, shared.device_data, &beta,
                               bad_desc, destination.device_data);
  if (status != CUDNN_STATUS_BAD_PARAM) {
    fprintf(stderr, "mismatched transform dimensions returned %d\n",
            (int)status);
    goto cleanup;
  }
  if (cudnnSetTensorNdDescriptor(bad_desc, type, 4, kDimensions,
                                 overlapping_strides) != CUDNN_STATUS_SUCCESS)
    goto cleanup;
  status = kTransformTensorABI(handle, &alpha, xd, shared.device_data, &beta,
                               bad_desc, destination.device_data);
  if (status != CUDNN_STATUS_BAD_PARAM) {
    fprintf(stderr, "overlapping transform output strides returned %d\n",
            (int)status);
    goto cleanup;
  }

  if (cudnnSetTensorNdDescriptor(bad_desc, type, 4, kDimensions,
                                 negative_strides) != CUDNN_STATUS_BAD_PARAM) {
    fprintf(stderr, "negative descriptor stride was not rejected\n");
    goto cleanup;
  }
  if (cudnnSetTensorNdDescriptor(bad_desc, type, 4, large_span_dimensions,
                                 large_span_strides) !=
      CUDNN_STATUS_NOT_SUPPORTED) {
    fprintf(stderr, "out-of-range signed tensor span was not rejected\n");
    goto cleanup;
  }

  if (cudaStreamSynchronize(stream) != cudaSuccess || !guarded_read(&shared) ||
      !guarded_read(&destination) ||
      !guarded_check(&shared, "invalid-call source") ||
      !guarded_check(&destination, "invalid-call destination") ||
      !guarded_matches(&shared, shared_values, "invalid-call source") ||
      !guarded_matches(&destination, destination_values,
                       "invalid-call destination"))
    goto cleanup;

  puts("PASS cudnnTransformTensor rejects overlap, bad shapes/types, misalignment, "
       "negative strides and out-of-range spans before writing");
  passed = 1;
cleanup:
  guarded_destroy(&destination);
  guarded_destroy(&shared);
  if (bad_desc)
    (void)cudnnDestroyTensorDescriptor(bad_desc);
  if (yd)
    (void)cudnnDestroyTensorDescriptor(yd);
  if (xd)
    (void)cudnnDestroyTensorDescriptor(xd);
  return passed;
}

int main(void) {
  cudnnHandle_t handle = NULL;
  cudaStream_t stream = NULL;
  int passed = 0;
  if (cudnnCreate(&handle) != CUDNN_STATUS_SUCCESS) {
    fprintf(stderr, "cudnnCreate failed\n");
    goto cleanup;
  }
  if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
    fprintf(stderr, "cudaStreamCreateWithFlags failed\n");
    goto cleanup;
  }
  if (!run_type_case(handle, stream, CUDNN_DATA_FLOAT) ||
      !run_type_case(handle, stream, CUDNN_DATA_HALF) ||
      !run_type_case(handle, stream, CUDNN_DATA_BFLOAT16) ||
      !check_rejections(handle, stream))
    goto cleanup;
  puts("PASS cuDNN legacy transform tensor FP32/FP16/BF16");
  passed = 1;
cleanup:
  if (stream)
    (void)cudaStreamDestroy(stream);
  if (handle)
    (void)cudnnDestroy(handle);
  return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
