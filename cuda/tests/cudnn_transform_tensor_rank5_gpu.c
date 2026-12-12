#include <cuda_runtime_api.h>
#include <cudnn.h>

#include "cudnn_test_float16.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
  kN = 1,
  kC = 2,
  kD = 2,
  kH = 2,
  kW = 3,
  kElements = kN * kC * kD * kH * kW,
  kXSpan = 45,
  kYSpan = 68,
  kGuardElements = 8
};

static const int kDimensions[5] = {kN, kC, kD, kH, kW};
static const int kXStrides[5] = {64, 24, 12, 6, 1};
static const int kYStrides[5] = {80, 1, 40, 20, 3};
static const float kCanary = -777.25f;

typedef struct {
  uint8_t *device_storage;
  uint8_t *device_data;
  uint8_t *host_storage;
  size_t count;
  size_t width;
  cudnnDataType_t type;
} GuardedBuffer;

static size_t offset5(const int strides[5], int n, int c, int d, int h,
                      int w) {
  return (size_t)n * (size_t)strides[0] +
         (size_t)c * (size_t)strides[1] +
         (size_t)d * (size_t)strides[2] +
         (size_t)h * (size_t)strides[3] +
         (size_t)w * (size_t)strides[4];
}

static size_t element_bytes(cudnnDataType_t type) {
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

static float load_value(const uint8_t *source, cudnnDataType_t type) {
  if (type == CUDNN_DATA_FLOAT) {
    float value;
    memcpy(&value, source, sizeof(value));
    return value;
  }
  uint16_t bits;
  memcpy(&bits, source, sizeof(bits));
  return cudnn_test_decode16(type, bits);
}

static uint8_t *element_pointer(const GuardedBuffer *buffer, size_t index) {
  return buffer->host_storage +
         (kGuardElements + index) * buffer->width;
}

static int buffer_create(GuardedBuffer *buffer, cudnnDataType_t type,
                         size_t count) {
  memset(buffer, 0, sizeof(*buffer));
  buffer->count = count;
  buffer->width = element_bytes(type);
  buffer->type = type;
  const size_t total = count + 2u * kGuardElements;
  buffer->host_storage = malloc(total * buffer->width);
  if (!buffer->host_storage)
    return 0;
  for (size_t i = 0; i < total; ++i)
    store_value(buffer->host_storage + i * buffer->width, type, kCanary);
  if (cudaMalloc((void **)&buffer->device_storage,
                 total * buffer->width) != cudaSuccess)
    return 0;
  buffer->device_data = buffer->device_storage + kGuardElements * buffer->width;
  return cudaMemcpy(buffer->device_storage, buffer->host_storage,
                    total * buffer->width, cudaMemcpyHostToDevice) ==
         cudaSuccess;
}

static void buffer_destroy(GuardedBuffer *buffer) {
  if (buffer->device_storage)
    (void)cudaFree(buffer->device_storage);
  free(buffer->host_storage);
  memset(buffer, 0, sizeof(*buffer));
}

static int buffer_upload(GuardedBuffer *buffer) {
  const size_t total = buffer->count + 2u * kGuardElements;
  return cudaMemcpy(buffer->device_storage, buffer->host_storage,
                    total * buffer->width, cudaMemcpyHostToDevice) ==
         cudaSuccess;
}

static int buffer_download(GuardedBuffer *buffer) {
  const size_t total = buffer->count + 2u * kGuardElements;
  return cudaMemcpy(buffer->host_storage, buffer->device_storage,
                    total * buffer->width, cudaMemcpyDeviceToHost) ==
         cudaSuccess;
}

static int compare_value(float actual, float expected, float tolerance) {
  if (isnan(expected))
    return isnan(actual);
  return fabsf(actual - expected) <= tolerance;
}

static int verify_buffer(const GuardedBuffer *buffer, const bool *occupied,
                         const float *expected, const char *name,
                         float tolerance) {
  for (size_t i = 0; i < buffer->count; ++i) {
    const float actual = load_value(element_pointer(buffer, i), buffer->type);
    const float wanted = occupied[i] ? expected[i] : quantize(buffer->type, kCanary);
    if (!compare_value(actual, wanted, tolerance)) {
      fprintf(stderr, "%s differs at physical element %zu: %.8g != %.8g\n",
              name, i, actual, wanted);
      return 0;
    }
  }
  for (size_t i = 0; i < kGuardElements; ++i) {
    const float before = load_value(buffer->host_storage + i * buffer->width,
                                    buffer->type);
    const float after = load_value(
        buffer->host_storage + (kGuardElements + buffer->count + i) *
                                   buffer->width,
        buffer->type);
    const float wanted = quantize(buffer->type, kCanary);
    if (!compare_value(before, wanted, tolerance) ||
        !compare_value(after, wanted, tolerance)) {
      fprintf(stderr, "%s guard changed at element %zu\n", name, i);
      return 0;
    }
  }
  return 1;
}

static int run_case(cudnnDataType_t type, const char *name) {
  cudnnHandle_t handle = NULL;
  cudnnTensorDescriptor_t x_desc = NULL, y_desc = NULL;
  GuardedBuffer x = {0}, y = {0};
  float x_expected[kXSpan] = {0};
  bool x_occupied[kXSpan] = {false};
  float expected[kYSpan] = {0};
  bool occupied[kYSpan] = {false};
  const float alpha = -1.25f;
  const float beta = 0.375f;
  const float tolerance = type == CUDNN_DATA_FLOAT
                              ? 1.0e-6f
                              : type == CUDNN_DATA_HALF ? 0.004f : 0.03f;
  int result = 1;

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
  REQUIRE_CUDNN(cudnnCreateTensorDescriptor(&x_desc));
  REQUIRE_CUDNN(cudnnCreateTensorDescriptor(&y_desc));
  REQUIRE_CUDNN(cudnnSetTensorNdDescriptor(x_desc, type, 5, kDimensions,
                                           kXStrides));
  REQUIRE_CUDNN(cudnnSetTensorNdDescriptor(y_desc, type, 5, kDimensions,
                                           kYStrides));
  if (!buffer_create(&x, type, kXSpan) || !buffer_create(&y, type, kYSpan)) {
    fprintf(stderr, "%s rank-5 transform allocation failed\n", name);
    goto cleanup;
  }

  for (int n = 0; n < kN; ++n)
    for (int c = 0; c < kC; ++c)
      for (int d = 0; d < kD; ++d)
        for (int h = 0; h < kH; ++h)
          for (int w = 0; w < kW; ++w) {
            const size_t x_offset = offset5(kXStrides, n, c, d, h, w);
            const size_t y_offset = offset5(kYStrides, n, c, d, h, w);
            const float source = quantize(type, (float)(1 + c * 20 + d * 7 +
                                                       h * 3 + w) * 0.125f);
            const float old = quantize(type, (float)(-2 + c * 5 + d * 2 +
                                                    h - w) * 0.25f);
            store_value(element_pointer(&x, x_offset), type, source);
            store_value(element_pointer(&y, y_offset), type, old);
            x_expected[x_offset] = source;
            x_occupied[x_offset] = true;
            expected[y_offset] = quantize(type, alpha * source + beta * old);
            occupied[y_offset] = true;
          }
  if (!buffer_upload(&x) || !buffer_upload(&y))
    goto cleanup;

  REQUIRE_CUDNN(cudnnTransformTensor(handle, &alpha, x_desc, x.device_data,
                                     &beta, y_desc, y.device_data));
  REQUIRE_CUDA(cudaDeviceSynchronize());
  if (!buffer_download(&x) || !buffer_download(&y) ||
      !verify_buffer(&x, x_occupied, x_expected, "rank-5 transform source",
                     tolerance) ||
      !verify_buffer(&y, occupied, expected, "rank-5 transform destination",
                     tolerance))
    goto cleanup;

  printf("PASS cuDNN %s rank-5 Tensor Transform with padded strides\n", name);
  result = 0;

cleanup:
  if (handle)
    (void)cudnnDestroy(handle);
  if (x_desc)
    (void)cudnnDestroyTensorDescriptor(x_desc);
  if (y_desc)
    (void)cudnnDestroyTensorDescriptor(y_desc);
  buffer_destroy(&x);
  buffer_destroy(&y);
  return result;
}

int main(void) {
  return run_case(CUDNN_DATA_FLOAT, "FP32") ||
         run_case(CUDNN_DATA_HALF, "FP16") ||
         run_case(CUDNN_DATA_BFLOAT16, "BF16");
}
