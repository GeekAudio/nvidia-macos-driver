#include <cuda_runtime_api.h>
#include <cudnn.h>

#include "cudnn_test_float16.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(CUDNN_STATUS_SUCCESS == 0, "cuDNN status ABI");
_Static_assert(CUDNN_TRANSFORM_FOLD == 0, "cuDNN folding ABI");

typedef cudnnStatus_t(CUDNNWINAPI *CudnnTransformTensorExABI)(
    cudnnHandle_t, const cudnnTensorTransformDescriptor_t, const void *,
    const cudnnTensorDescriptor_t, const void *, const void *,
    const cudnnTensorDescriptor_t, void *);
static CudnnTransformTensorExABI const kTransformTensorExABI =
    cudnnTransformTensorEx;

enum {
  kN = 1,
  kC = 2,
  kH = 3,
  kW = 4,
  kSourceElements = 64,
  kDestinationElements = 80,
  kGuardElements = 4
};

static const int kDimensions[4] = {kN, kC, kH, kW};
static const int kSourceStrides[4] = {100, 40, 8, 1};
static const int kPaddedDimensions[4] = {1, 2, 3, 4};
static const int kDestinationStrides[4] = {100, 1, 20, 3};
static const int32_t kPadBefore[4] = {0, 0, 1, -1};
static const int32_t kPadAfter[4] = {0, 0, -1, 1};
static const float kCanary = -8123.25f;

typedef struct DeviceBuffer {
  float *device_storage;
  float *device_data;
  float *host_storage;
  size_t data_elements;
} DeviceBuffer;

#define CHECK(condition, message)                                              \
  do {                                                                         \
    if (!(condition)) {                                                        \
      fprintf(stderr, "FAIL: %s (line %d)\n", message, __LINE__);             \
      goto cleanup;                                                            \
    }                                                                          \
  } while (0)

static size_t offset4(const int strides[4], int n, int c, int h, int w) {
  return (size_t)n * (size_t)strides[0] +
         (size_t)c * (size_t)strides[1] +
         (size_t)h * (size_t)strides[2] +
         (size_t)w * (size_t)strides[3];
}

static float input_value(int n, int c, int h, int w) {
  return (float)(1000 * n + 100 * c + 10 * h + w + 1);
}

static int buffer_create(DeviceBuffer *buffer, size_t data_elements) {
  const size_t total = data_elements + 2u * kGuardElements;
  memset(buffer, 0, sizeof(*buffer));
  buffer->data_elements = data_elements;
  buffer->host_storage = (float *)malloc(total * sizeof(float));
  if (!buffer->host_storage)
    return 0;
  for (size_t i = 0; i < total; ++i)
    buffer->host_storage[i] = kCanary;
  if (cudaMalloc((void **)&buffer->device_storage, total * sizeof(float)) !=
      cudaSuccess)
    return 0;
  buffer->device_data = buffer->device_storage + kGuardElements;
  return cudaMemcpy(buffer->device_storage, buffer->host_storage,
                    total * sizeof(float), cudaMemcpyHostToDevice) ==
         cudaSuccess;
}

static void buffer_clear(DeviceBuffer *buffer) {
  const size_t total = buffer->data_elements + 2u * kGuardElements;
  for (size_t i = 0; i < total; ++i)
    buffer->host_storage[i] = kCanary;
}

static int buffer_upload(DeviceBuffer *buffer) {
  const size_t total = buffer->data_elements + 2u * kGuardElements;
  return cudaMemcpy(buffer->device_storage, buffer->host_storage,
                    total * sizeof(float), cudaMemcpyHostToDevice) ==
         cudaSuccess;
}

static int buffer_read(DeviceBuffer *buffer) {
  const size_t total = buffer->data_elements + 2u * kGuardElements;
  return cudaMemcpy(buffer->host_storage, buffer->device_storage,
                    total * sizeof(float), cudaMemcpyDeviceToHost) ==
         cudaSuccess;
}

static void buffer_destroy(DeviceBuffer *buffer) {
  if (buffer->device_storage)
    (void)cudaFree(buffer->device_storage);
  free(buffer->host_storage);
  memset(buffer, 0, sizeof(*buffer));
}

static int buffer_guards_match(const DeviceBuffer *buffer, const char *name) {
  const size_t trailing = kGuardElements + buffer->data_elements;
  for (size_t i = 0; i < kGuardElements; ++i) {
    if (buffer->host_storage[i] != kCanary ||
        buffer->host_storage[trailing + i] != kCanary) {
      fprintf(stderr, "%s outer guard changed at element %zu\n", name, i);
      return 0;
    }
  }
  return 1;
}

static void buffer_init_source(DeviceBuffer *buffer) {
  buffer_clear(buffer);
  float *data = buffer->host_storage + kGuardElements;
  for (int n = 0; n < kN; ++n)
    for (int c = 0; c < kC; ++c)
      for (int h = 0; h < kH; ++h)
        for (int w = 0; w < kW; ++w)
          data[offset4(kSourceStrides, n, c, h, w)] =
              input_value(n, c, h, w);
}

static int check_source_unchanged(const DeviceBuffer *buffer) {
  const float *data = buffer->host_storage + kGuardElements;
  bool occupied[kSourceElements] = {false};
  for (int n = 0; n < kN; ++n)
    for (int c = 0; c < kC; ++c)
      for (int h = 0; h < kH; ++h)
        for (int w = 0; w < kW; ++w) {
          const size_t offset = offset4(kSourceStrides, n, c, h, w);
          occupied[offset] = true;
          if (data[offset] != input_value(n, c, h, w)) {
            fprintf(stderr, "source changed at logical element %zu\n", offset);
            return 0;
          }
        }
  for (size_t i = 0; i < kSourceElements; ++i) {
    if (!occupied[i] && data[i] != kCanary) {
      fprintf(stderr, "source stride gap changed at element %zu\n", i);
      return 0;
    }
  }
  return buffer_guards_match(buffer, "source");
}

static int check_padded_output(const DeviceBuffer *buffer) {
  const float *data = buffer->host_storage + kGuardElements;
  bool occupied[kDestinationElements] = {false};
  for (int n = 0; n < kPaddedDimensions[0]; ++n)
    for (int c = 0; c < kPaddedDimensions[1]; ++c)
      for (int h = 0; h < kPaddedDimensions[2]; ++h)
        for (int w = 0; w < kPaddedDimensions[3]; ++w) {
          const size_t offset = offset4(kDestinationStrides, n, c, h, w);
          occupied[offset] = true;
          float expected = 0.0f;
          if (h >= 1 && h < 3 && w < 3)
            expected = input_value(n, c, h - 1, w + 1);
          if (data[offset] != expected) {
            fprintf(stderr,
                    "pad/crop output differs at n=%d c=%d h=%d w=%d: "
                    "expected %.6g got %.6g\n",
                    n, c, h, w, expected, data[offset]);
            return 0;
          }
        }
  for (size_t i = 0; i < kDestinationElements; ++i) {
    if (!occupied[i] && data[i] != kCanary) {
      fprintf(stderr, "destination stride gap changed at element %zu\n", i);
      return 0;
    }
  }
  return buffer_guards_match(buffer, "padded destination");
}

static int check_scaled_output(const DeviceBuffer *buffer,
                               const float old_values[kDestinationElements],
                               float alpha, float beta) {
  const float *data = buffer->host_storage + kGuardElements;
  bool occupied[kDestinationElements] = {false};
  for (int n = 0; n < kN; ++n)
    for (int c = 0; c < kC; ++c)
      for (int h = 0; h < kH; ++h)
        for (int w = 0; w < kW; ++w) {
          const size_t offset = offset4(kDestinationStrides, n, c, h, w);
          occupied[offset] = true;
          const float expected =
              alpha * input_value(n, c, h, w) + beta * old_values[offset];
          if (fabsf(data[offset] - expected) > 1.0e-6f) {
            fprintf(stderr, "scaled output differs at element %zu\n", offset);
            return 0;
          }
        }
  for (size_t i = 0; i < kDestinationElements; ++i) {
    if (!occupied[i] && data[i] != kCanary) {
      fprintf(stderr, "un-padded destination gap changed at element %zu\n", i);
      return 0;
    }
  }
  return buffer_guards_match(buffer, "scaled destination");
}

static int check_entire_buffer_canary(const DeviceBuffer *buffer,
                                      const char *name) {
  const size_t total = buffer->data_elements + 2u * kGuardElements;
  for (size_t i = 0; i < total; ++i) {
    if (buffer->host_storage[i] != kCanary) {
      fprintf(stderr, "%s was written at storage element %zu\n", name, i);
      return 0;
    }
  }
  return 1;
}

static cudnnStatus_t make_tensor(cudnnTensorDescriptor_t *descriptor,
                                 const int dimensions[4],
                                 const int strides[4]) {
  cudnnStatus_t status = cudnnCreateTensorDescriptor(descriptor);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  return cudnnSetTensorNdDescriptor(*descriptor, CUDNN_DATA_FLOAT, 4,
                                    dimensions, strides);
}

static int run_rank5_no_padding(cudnnHandle_t handle) {
  enum { kRank = 5, kElements = 16, kSourceStorage = 20, kDestStorage = 24 };
  const int dimensions[kRank] = {1, 2, 2, 2, 2};
  const int source_strides[kRank] = {20, 10, 5, 2, 1};
  const int dest_strides[kRank] = {24, 12, 6, 2, 1};
  float source_host[kSourceStorage], dest_host[kDestStorage];
  float source_initial[kSourceStorage], dest_initial[kDestStorage];
  cudnnTensorDescriptor_t source_desc = NULL, dest_desc = NULL;
  cudnnTensorDescriptor_t packed_desc = NULL;
  cudnnTensorTransformDescriptor_t transform = NULL;
  float *source_data = NULL, *dest_data = NULL;
  const float alpha = 0.75f, beta = -0.25f;
  int passed = 0;

  for (size_t i = 0; i < kSourceStorage; ++i)
    source_host[i] = -700.0f;
  for (size_t i = 0; i < kDestStorage; ++i)
    dest_host[i] = -900.0f;
  for (int n = 0; n < dimensions[0]; ++n)
    for (int c = 0; c < dimensions[1]; ++c)
      for (int d = 0; d < dimensions[2]; ++d)
        for (int h = 0; h < dimensions[3]; ++h)
          for (int w = 0; w < dimensions[4]; ++w) {
            const size_t source_offset = (size_t)n * source_strides[0] +
                (size_t)c * source_strides[1] + (size_t)d * source_strides[2] +
                (size_t)h * source_strides[3] + (size_t)w * source_strides[4];
            const size_t dest_offset = (size_t)n * dest_strides[0] +
                (size_t)c * dest_strides[1] + (size_t)d * dest_strides[2] +
                (size_t)h * dest_strides[3] + (size_t)w * dest_strides[4];
            source_host[source_offset] = (float)(100 * c + 10 * d + 2 * h + w);
            dest_host[dest_offset] = (float)(300 + 20 * c + 3 * d + h + w);
          }
  memcpy(source_initial, source_host, sizeof(source_host));
  memcpy(dest_initial, dest_host, sizeof(dest_host));

  CHECK(cudnnCreateTensorDescriptor(&source_desc) == CUDNN_STATUS_SUCCESS,
        "create rank-5 Ex source descriptor");
  CHECK(cudnnCreateTensorDescriptor(&dest_desc) == CUDNN_STATUS_SUCCESS,
        "create rank-5 Ex destination descriptor");
  CHECK(cudnnCreateTensorDescriptor(&packed_desc) == CUDNN_STATUS_SUCCESS,
        "create rank-5 Ex packed descriptor");
  CHECK(cudnnSetTensorNdDescriptor(source_desc, CUDNN_DATA_FLOAT, kRank,
                                   dimensions, source_strides) ==
            CUDNN_STATUS_SUCCESS,
        "configure rank-5 Ex source descriptor");
  CHECK(cudnnSetTensorNdDescriptor(dest_desc, CUDNN_DATA_FLOAT, kRank,
                                   dimensions, dest_strides) ==
            CUDNN_STATUS_SUCCESS,
        "configure rank-5 Ex destination descriptor");
  CHECK(cudnnCreateTensorTransformDescriptor(&transform) ==
            CUDNN_STATUS_SUCCESS,
        "create rank-5 Ex transform descriptor");
  CHECK(cudnnSetTensorTransformDescriptor(
            transform, kRank, CUDNN_TENSOR_NCHW, NULL, NULL, NULL,
            CUDNN_TRANSFORM_UNFOLD) == CUDNN_STATUS_SUCCESS,
        "configure rank-5 Ex no-padding transform");

  size_t packed_size = 0;
  CHECK(cudnnInitTransformDest(transform, source_desc, packed_desc,
                               &packed_size) == CUDNN_STATUS_SUCCESS,
        "initialize rank-5 Ex destination descriptor");
  cudnnDataType_t packed_type = CUDNN_DATA_DOUBLE;
  int packed_rank = 0, packed_dimensions[kRank] = {0};
  int packed_strides[kRank] = {0};
  CHECK(cudnnGetTensorNdDescriptor(packed_desc, kRank, &packed_type,
                                   &packed_rank, packed_dimensions,
                                   packed_strides) == CUDNN_STATUS_SUCCESS,
        "query rank-5 Ex packed descriptor");
  CHECK(packed_type == CUDNN_DATA_FLOAT && packed_rank == kRank &&
            memcmp(packed_dimensions, dimensions, sizeof(dimensions)) == 0 &&
            packed_size == (size_t)kElements * sizeof(float),
        "rank-5 Ex packed descriptor geometry");

  CHECK(cudaMalloc((void **)&source_data, sizeof(source_host)) == cudaSuccess,
        "allocate rank-5 Ex source");
  CHECK(cudaMalloc((void **)&dest_data, sizeof(dest_host)) == cudaSuccess,
        "allocate rank-5 Ex destination");
  CHECK(cudaMemcpy(source_data, source_host, sizeof(source_host),
                   cudaMemcpyHostToDevice) == cudaSuccess,
        "upload rank-5 Ex source");
  CHECK(cudaMemcpy(dest_data, dest_host, sizeof(dest_host),
                   cudaMemcpyHostToDevice) == cudaSuccess,
        "upload rank-5 Ex destination");
  CHECK(cudnnTransformTensorEx(handle, transform, &alpha, source_desc,
                               source_data, &beta, dest_desc, dest_data) ==
            CUDNN_STATUS_SUCCESS,
        "launch rank-5 Ex no-padding transform");
  CHECK(cudaDeviceSynchronize() == cudaSuccess,
        "synchronize rank-5 Ex transform");
  CHECK(cudaMemcpy(dest_host, dest_data, sizeof(dest_host),
                   cudaMemcpyDeviceToHost) == cudaSuccess,
        "read rank-5 Ex destination");
  for (size_t i = 0; i < kSourceStorage; ++i)
    CHECK(source_host[i] == source_initial[i],
          "rank-5 Ex source remains unchanged");
  for (int n = 0; n < dimensions[0]; ++n)
    for (int c = 0; c < dimensions[1]; ++c)
      for (int d = 0; d < dimensions[2]; ++d)
        for (int h = 0; h < dimensions[3]; ++h)
          for (int w = 0; w < dimensions[4]; ++w) {
            const size_t source_offset = (size_t)n * source_strides[0] +
                (size_t)c * source_strides[1] + (size_t)d * source_strides[2] +
                (size_t)h * source_strides[3] + (size_t)w * source_strides[4];
            const size_t dest_offset = (size_t)n * dest_strides[0] +
                (size_t)c * dest_strides[1] + (size_t)d * dest_strides[2] +
                (size_t)h * dest_strides[3] + (size_t)w * dest_strides[4];
            const float expected = alpha * source_initial[source_offset] +
                beta * dest_initial[dest_offset];
            CHECK(fabsf(dest_host[dest_offset] - expected) <= 1.0e-6f,
                  "rank-5 Ex result");
          }
  for (size_t i = 0; i < kDestStorage; ++i) {
    bool logical = false;
    for (int n = 0; n < dimensions[0] && !logical; ++n)
      for (int c = 0; c < dimensions[1] && !logical; ++c)
        for (int d = 0; d < dimensions[2] && !logical; ++d)
          for (int h = 0; h < dimensions[3] && !logical; ++h)
            for (int w = 0; w < dimensions[4]; ++w) {
              const size_t offset = (size_t)n * dest_strides[0] +
                  (size_t)c * dest_strides[1] + (size_t)d * dest_strides[2] +
                  (size_t)h * dest_strides[3] + (size_t)w * dest_strides[4];
              if (offset == i) {
                logical = true;
                break;
              }
            }
    CHECK(logical || dest_host[i] == dest_initial[i],
          "rank-5 Ex destination stride gap");
  }
  puts("PASS cudnnTransformTensorEx rank-5 no-padding alpha/beta path");
  passed = 1;

cleanup:
  if (dest_data)
    (void)cudaFree(dest_data);
  if (source_data)
    (void)cudaFree(source_data);
  if (transform)
    (void)cudnnDestroyTensorTransformDescriptor(transform);
  if (packed_desc)
    (void)cudnnDestroyTensorDescriptor(packed_desc);
  if (dest_desc)
    (void)cudnnDestroyTensorDescriptor(dest_desc);
  if (source_desc)
    (void)cudnnDestroyTensorDescriptor(source_desc);
  return passed;
}

static int run_rank5_padding(cudnnHandle_t handle) {
  enum { kRank = 5, kSourceStorage = 40, kDestinationStorage = 48 };
  const int source_dimensions[kRank] = {1, 2, 2, 2, 2};
  const int source_strides[kRank] = {40, 20, 10, 3, 1};
  const int destination_dimensions[kRank] = {1, 2, 2, 3, 2};
  const int destination_strides[kRank] = {48, 24, 12, 3, 1};
  const int32_t pad_before[kRank] = {0, 0, 1, 0, -1};
  const int32_t pad_after[kRank] = {0, 0, -1, 1, 1};
  float source_host[kSourceStorage], destination_host[kDestinationStorage];
  float source_initial[kSourceStorage], destination_initial[kDestinationStorage];
  cudnnTensorDescriptor_t source_desc = NULL, destination_desc = NULL;
  cudnnTensorDescriptor_t packed_desc = NULL;
  cudnnTensorTransformDescriptor_t transform = NULL;
  float *source_data = NULL, *destination_data = NULL;
  const float one = 1.0f, zero = 0.0f, canary = -4100.0f;
  int passed = 0;

  for (size_t i = 0; i < kSourceStorage; ++i)
    source_host[i] = canary;
  for (size_t i = 0; i < kDestinationStorage; ++i)
    destination_host[i] = canary + 1.0f;
  for (int n = 0; n < source_dimensions[0]; ++n)
    for (int c = 0; c < source_dimensions[1]; ++c)
      for (int d = 0; d < source_dimensions[2]; ++d)
        for (int h = 0; h < source_dimensions[3]; ++h)
          for (int w = 0; w < source_dimensions[4]; ++w) {
            const size_t offset = (size_t)n * source_strides[0] +
                (size_t)c * source_strides[1] + (size_t)d * source_strides[2] +
                (size_t)h * source_strides[3] + (size_t)w * source_strides[4];
            source_host[offset] = (float)(1000 * c + 100 * d + 10 * h + w);
          }
  memcpy(source_initial, source_host, sizeof(source_host));
  memcpy(destination_initial, destination_host, sizeof(destination_host));

  CHECK(cudnnCreateTensorDescriptor(&source_desc) == CUDNN_STATUS_SUCCESS,
        "create rank-5 padded Ex source descriptor");
  CHECK(cudnnCreateTensorDescriptor(&destination_desc) == CUDNN_STATUS_SUCCESS,
        "create rank-5 padded Ex destination descriptor");
  CHECK(cudnnCreateTensorDescriptor(&packed_desc) == CUDNN_STATUS_SUCCESS,
        "create rank-5 padded Ex packed descriptor");
  CHECK(cudnnSetTensorNdDescriptor(source_desc, CUDNN_DATA_FLOAT, kRank,
                                   source_dimensions, source_strides) ==
            CUDNN_STATUS_SUCCESS,
        "configure rank-5 padded Ex source descriptor");
  CHECK(cudnnSetTensorNdDescriptor(destination_desc, CUDNN_DATA_FLOAT, kRank,
                                   destination_dimensions, destination_strides) ==
            CUDNN_STATUS_SUCCESS,
        "configure rank-5 padded Ex destination descriptor");
  CHECK(cudnnCreateTensorTransformDescriptor(&transform) ==
            CUDNN_STATUS_SUCCESS,
        "create rank-5 padded Ex transform descriptor");
  CHECK(cudnnSetTensorTransformDescriptor(
            transform, kRank, CUDNN_TENSOR_NCHW, pad_before, pad_after, NULL,
            CUDNN_TRANSFORM_UNFOLD) == CUDNN_STATUS_SUCCESS,
        "configure rank-5 padded Ex transform");

  size_t packed_size = 0;
  CHECK(cudnnInitTransformDest(transform, source_desc, packed_desc,
                               &packed_size) == CUDNN_STATUS_SUCCESS,
        "initialize rank-5 padded Ex destination descriptor");
  int packed_dimensions[kRank] = {0}, packed_strides[kRank] = {0};
  cudnnDataType_t packed_type = CUDNN_DATA_DOUBLE;
  int packed_rank = 0;
  CHECK(cudnnGetTensorNdDescriptor(packed_desc, kRank, &packed_type,
                                   &packed_rank, packed_dimensions,
                                   packed_strides) == CUDNN_STATUS_SUCCESS,
        "query rank-5 padded Ex packed descriptor");
  CHECK(packed_type == CUDNN_DATA_FLOAT && packed_rank == kRank &&
            memcmp(packed_dimensions, destination_dimensions,
                   sizeof(destination_dimensions)) == 0 &&
            packed_size == (size_t)1 * 2 * 2 * 3 * 2 * sizeof(float),
        "rank-5 padded Ex packed descriptor geometry");

  CHECK(cudaMalloc((void **)&source_data, sizeof(source_host)) == cudaSuccess,
        "allocate rank-5 padded Ex source");
  CHECK(cudaMalloc((void **)&destination_data, sizeof(destination_host)) ==
            cudaSuccess,
        "allocate rank-5 padded Ex destination");
  CHECK(cudaMemcpy(source_data, source_host, sizeof(source_host),
                   cudaMemcpyHostToDevice) == cudaSuccess,
        "upload rank-5 padded Ex source");
  CHECK(cudaMemcpy(destination_data, destination_host, sizeof(destination_host),
                   cudaMemcpyHostToDevice) == cudaSuccess,
        "upload rank-5 padded Ex destination");
  CHECK(cudnnTransformTensorEx(handle, transform, &one, source_desc,
                               source_data, &zero, destination_desc,
                               destination_data) == CUDNN_STATUS_SUCCESS,
        "launch rank-5 padded Ex transform");
  CHECK(cudaDeviceSynchronize() == cudaSuccess,
        "synchronize rank-5 padded Ex transform");
  CHECK(cudaMemcpy(source_host, source_data, sizeof(source_host),
                   cudaMemcpyDeviceToHost) == cudaSuccess &&
            cudaMemcpy(destination_host, destination_data,
                       sizeof(destination_host), cudaMemcpyDeviceToHost) ==
                cudaSuccess,
        "read rank-5 padded Ex buffers");

  CHECK(memcmp(source_host, source_initial, sizeof(source_host)) == 0,
        "rank-5 padded Ex source remains unchanged");
  for (int n = 0; n < destination_dimensions[0]; ++n)
    for (int c = 0; c < destination_dimensions[1]; ++c)
      for (int d = 0; d < destination_dimensions[2]; ++d)
        for (int h = 0; h < destination_dimensions[3]; ++h)
          for (int w = 0; w < destination_dimensions[4]; ++w) {
            const size_t destination_offset = (size_t)n * destination_strides[0] +
                (size_t)c * destination_strides[1] +
                (size_t)d * destination_strides[2] +
                (size_t)h * destination_strides[3] +
                (size_t)w * destination_strides[4];
            const int source_d = d - pad_before[2];
            const int source_h = h - pad_before[3];
            const int source_w = w - pad_before[4];
            float expected = 0.0f;
            if (source_d >= 0 && source_d < source_dimensions[2] &&
                source_h >= 0 && source_h < source_dimensions[3] &&
                source_w >= 0 && source_w < source_dimensions[4]) {
              const size_t source_offset = (size_t)n * source_strides[0] +
                  (size_t)c * source_strides[1] +
                  (size_t)source_d * source_strides[2] +
                  (size_t)source_h * source_strides[3] +
                  (size_t)source_w * source_strides[4];
              expected = source_initial[source_offset];
            }
            CHECK(destination_host[destination_offset] == expected,
                  "rank-5 padded Ex logical output");
          }
  for (size_t i = 0; i < kDestinationStorage; ++i) {
    bool logical = false;
    for (int n = 0; n < destination_dimensions[0] && !logical; ++n)
      for (int c = 0; c < destination_dimensions[1] && !logical; ++c)
        for (int d = 0; d < destination_dimensions[2] && !logical; ++d)
          for (int h = 0; h < destination_dimensions[3] && !logical; ++h)
            for (int w = 0; w < destination_dimensions[4]; ++w) {
              const size_t offset = (size_t)n * destination_strides[0] +
                  (size_t)c * destination_strides[1] +
                  (size_t)d * destination_strides[2] +
                  (size_t)h * destination_strides[3] +
                  (size_t)w * destination_strides[4];
              if (offset == i) {
                logical = true;
                break;
              }
            }
    CHECK(logical || destination_host[i] == destination_initial[i],
          "rank-5 padded Ex destination stride gap");
  }
  puts("PASS cudnnTransformTensorEx rank-5 mixed pad/crop and strides");
  passed = 1;

cleanup:
  if (destination_data)
    (void)cudaFree(destination_data);
  if (source_data)
    (void)cudaFree(source_data);
  if (transform)
    (void)cudnnDestroyTensorTransformDescriptor(transform);
  if (packed_desc)
    (void)cudnnDestroyTensorDescriptor(packed_desc);
  if (destination_desc)
    (void)cudnnDestroyTensorDescriptor(destination_desc);
  if (source_desc)
    (void)cudnnDestroyTensorDescriptor(source_desc);
  return passed;
}

static int run_rank5_folding(cudnnHandle_t handle) {
  enum { kRank = 5, kSourceStorage = 40, kDestinationStorage = 64 };
  const int source_dimensions[kRank] = {1, 1, 2, 2, 2};
  const int source_strides[kRank] = {40, 40, 20, 5, 1};
  const int destination_dimensions[kRank] = {1, 8, 1, 1, 1};
  const int destination_strides[kRank] = {64, 8, 8, 1, 1};
  const uint32_t fold[kRank - 2] = {2, 2, 2};
  float source_host[kSourceStorage], destination_host[kDestinationStorage];
  float source_initial[kSourceStorage], destination_initial[kDestinationStorage];
  float roundtrip_initial[kSourceStorage];
  cudnnTensorDescriptor_t source_desc = NULL, destination_desc = NULL;
  cudnnTensorDescriptor_t packed_desc = NULL;
  cudnnTensorTransformDescriptor_t transform = NULL;
  float *source_data = NULL, *destination_data = NULL, *roundtrip_data = NULL;
  const float one = 1.0f, zero = 0.0f, canary = -5200.0f;
  int passed = 0;

  for (size_t i = 0; i < kSourceStorage; ++i)
    source_host[i] = canary;
  for (size_t i = 0; i < kDestinationStorage; ++i)
    destination_host[i] = canary + 1.0f;
  for (int d = 0; d < source_dimensions[2]; ++d)
    for (int h = 0; h < source_dimensions[3]; ++h)
      for (int w = 0; w < source_dimensions[4]; ++w) {
        const size_t offset = (size_t)d * source_strides[2] +
            (size_t)h * source_strides[3] + (size_t)w * source_strides[4];
        source_host[offset] = (float)(100 * d + 10 * h + w);
      }
  memcpy(source_initial, source_host, sizeof(source_host));
  memcpy(destination_initial, destination_host, sizeof(destination_host));
  memcpy(roundtrip_initial, source_host, sizeof(roundtrip_initial));
  for (size_t i = 0; i < kSourceStorage; ++i)
    roundtrip_initial[i] = canary + 2.0f;

  CHECK(cudnnCreateTensorDescriptor(&source_desc) == CUDNN_STATUS_SUCCESS,
        "create rank-5 folding source descriptor");
  CHECK(cudnnCreateTensorDescriptor(&destination_desc) == CUDNN_STATUS_SUCCESS,
        "create rank-5 folding destination descriptor");
  CHECK(cudnnCreateTensorDescriptor(&packed_desc) == CUDNN_STATUS_SUCCESS,
        "create rank-5 folding packed descriptor");
  CHECK(cudnnSetTensorNdDescriptor(source_desc, CUDNN_DATA_FLOAT, kRank,
                                   source_dimensions, source_strides) ==
            CUDNN_STATUS_SUCCESS,
        "configure rank-5 folding source descriptor");
  CHECK(cudnnSetTensorNdDescriptor(destination_desc, CUDNN_DATA_FLOAT, kRank,
                                   destination_dimensions, destination_strides) ==
            CUDNN_STATUS_SUCCESS,
        "configure rank-5 folding destination descriptor");
  CHECK(cudnnCreateTensorTransformDescriptor(&transform) ==
            CUDNN_STATUS_SUCCESS,
        "create rank-5 folding transform descriptor");
  CHECK(cudnnSetTensorTransformDescriptor(
            transform, kRank, CUDNN_TENSOR_NCHW, NULL, NULL, fold,
            CUDNN_TRANSFORM_FOLD) == CUDNN_STATUS_SUCCESS,
        "configure rank-5 H/W folding transform");

  size_t packed_size = 0;
  CHECK(cudnnInitTransformDest(transform, source_desc, packed_desc,
                               &packed_size) == CUDNN_STATUS_SUCCESS,
        "initialize rank-5 folding destination descriptor");
  int packed_dimensions[kRank] = {0}, packed_strides[kRank] = {0};
  cudnnDataType_t packed_type = CUDNN_DATA_DOUBLE;
  int packed_rank = 0;
  CHECK(cudnnGetTensorNdDescriptor(packed_desc, kRank, &packed_type,
                                   &packed_rank, packed_dimensions,
                                   packed_strides) == CUDNN_STATUS_SUCCESS,
        "query rank-5 folding packed descriptor");
  CHECK(packed_type == CUDNN_DATA_FLOAT && packed_rank == kRank &&
            memcmp(packed_dimensions, destination_dimensions,
                   sizeof(destination_dimensions)) == 0 &&
            packed_size == (size_t)1 * 8 * sizeof(float),
        "rank-5 folding packed descriptor geometry");

  CHECK(cudaMalloc((void **)&source_data, sizeof(source_host)) == cudaSuccess,
        "allocate rank-5 folding source");
  CHECK(cudaMalloc((void **)&destination_data, sizeof(destination_host)) ==
            cudaSuccess,
        "allocate rank-5 folding destination");
  CHECK(cudaMemcpy(source_data, source_host, sizeof(source_host),
                   cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(destination_data, destination_host,
                       sizeof(destination_host), cudaMemcpyHostToDevice) ==
                cudaSuccess,
        "upload rank-5 folding buffers");
  CHECK(cudnnTransformTensorEx(handle, transform, &one, source_desc,
                               source_data, &zero, destination_desc,
                               destination_data) == CUDNN_STATUS_SUCCESS,
        "launch rank-5 H/W folding transform");
  CHECK(cudaDeviceSynchronize() == cudaSuccess &&
            cudaMemcpy(source_host, source_data, sizeof(source_host),
                       cudaMemcpyDeviceToHost) == cudaSuccess &&
            cudaMemcpy(destination_host, destination_data,
                       sizeof(destination_host), cudaMemcpyDeviceToHost) ==
                cudaSuccess,
        "read rank-5 folding buffers");
  CHECK(memcmp(source_host, source_initial, sizeof(source_host)) == 0,
        "rank-5 folding source remains unchanged");
  for (int c = 0; c < destination_dimensions[1]; ++c)
    for (int d = 0; d < destination_dimensions[2]; ++d) {
      const size_t destination_offset = (size_t)c * destination_strides[1] +
          (size_t)d * destination_strides[2];
      const int source_d = c / 4;
      const int phase = c % 4;
      const int source_h = phase / 2;
      const int source_w = phase % 2;
      const size_t source_offset = (size_t)source_d * source_strides[2] +
          (size_t)source_h * source_strides[3] +
          (size_t)source_w * source_strides[4];
      CHECK(destination_host[destination_offset] == source_initial[source_offset],
            "rank-5 folding logical output");
    }
  for (size_t i = 0; i < kDestinationStorage; ++i) {
    bool logical = false;
    for (int c = 0; c < destination_dimensions[1] && !logical; ++c)
      for (int d = 0; d < destination_dimensions[2]; ++d) {
        const size_t offset = (size_t)c * destination_strides[1] +
            (size_t)d * destination_strides[2];
        if (offset == i) {
          logical = true;
          break;
        }
      }
    CHECK(logical || destination_host[i] == destination_initial[i],
          "rank-5 folding destination stride gap");
  }

  CHECK(cudnnSetTensorTransformDescriptor(
            transform, kRank, CUDNN_TENSOR_NCHW, NULL, NULL, fold,
            CUDNN_TRANSFORM_UNFOLD) == CUDNN_STATUS_SUCCESS,
        "configure rank-5 H/W unfolding transform");
  CHECK(cudaMalloc((void **)&roundtrip_data, sizeof(source_host)) ==
            cudaSuccess,
        "allocate rank-5 unfolding destination");
  CHECK(cudaMemcpy(roundtrip_data, roundtrip_initial,
                   sizeof(source_host), cudaMemcpyHostToDevice) ==
            cudaSuccess,
        "initialize rank-5 unfolding destination");
  CHECK(cudnnTransformTensorEx(handle, transform, &one, destination_desc,
                               destination_data, &zero, source_desc,
                               roundtrip_data) == CUDNN_STATUS_SUCCESS,
        "launch rank-5 H/W unfolding transform");
  CHECK(cudaDeviceSynchronize() == cudaSuccess &&
            cudaMemcpy(source_host, roundtrip_data, sizeof(source_host),
                       cudaMemcpyDeviceToHost) == cudaSuccess,
        "read rank-5 unfolding destination");
  for (int d = 0; d < source_dimensions[2]; ++d)
    for (int h = 0; h < source_dimensions[3]; ++h)
      for (int w = 0; w < source_dimensions[4]; ++w) {
        const size_t offset = (size_t)d * source_strides[2] +
            (size_t)h * source_strides[3] + (size_t)w * source_strides[4];
        CHECK(source_host[offset] == source_initial[offset],
              "rank-5 unfolding logical output");
      }
  puts("PASS cudnnTransformTensorEx rank-5 H/W folding and unfolding");
  passed = 1;

cleanup:
  if (roundtrip_data)
    (void)cudaFree(roundtrip_data);
  if (destination_data)
    (void)cudaFree(destination_data);
  if (source_data)
    (void)cudaFree(source_data);
  if (transform)
    (void)cudnnDestroyTensorTransformDescriptor(transform);
  if (packed_desc)
    (void)cudnnDestroyTensorDescriptor(packed_desc);
  if (destination_desc)
    (void)cudnnDestroyTensorDescriptor(destination_desc);
  if (source_desc)
    (void)cudnnDestroyTensorDescriptor(source_desc);
  return passed;
}

static int run_rank5_folding_mixed(cudnnHandle_t handle,
                                   cudnnDataType_t data_type,
                                   const char *name) {
  enum { kRank = 5, kSourceStorage = 24, kDestinationStorage = 16 };
  const int source_dimensions[kRank] = {1, 1, 2, 2, 2};
  const int source_strides[kRank] = {24, 24, 16, 4, 1};
  const int destination_dimensions[kRank] = {1, 8, 1, 1, 1};
  const int destination_strides[kRank] = {16, 2, 2, 1, 1};
  const uint32_t fold[kRank - 2] = {2, 2, 2};
  uint16_t source_host[kSourceStorage];
  uint16_t destination_host[kDestinationStorage];
  uint16_t source_initial[kSourceStorage];
  uint16_t destination_initial[kDestinationStorage];
  uint16_t roundtrip_initial[kSourceStorage];
  cudnnTensorDescriptor_t source_desc = NULL, destination_desc = NULL;
  cudnnTensorTransformDescriptor_t transform = NULL;
  uint16_t *source_data = NULL, *destination_data = NULL,
           *roundtrip_data = NULL;
  const float one = 1.0f, zero = 0.0f, canary = -5200.0f;
  const uint16_t canary_bits = cudnn_test_encode16(data_type, canary);
  int passed = 0;

  for (size_t i = 0; i < kSourceStorage; ++i)
    source_host[i] = canary_bits;
  for (size_t i = 0; i < kDestinationStorage; ++i)
    destination_host[i] = canary_bits;
  for (int d = 0; d < source_dimensions[2]; ++d)
    for (int h = 0; h < source_dimensions[3]; ++h)
      for (int w = 0; w < source_dimensions[4]; ++w) {
        const size_t offset = (size_t)d * source_strides[2] +
            (size_t)h * source_strides[3] + (size_t)w * source_strides[4];
        source_host[offset] = cudnn_test_encode16(
            data_type, (float)(100 * d + 10 * h + w));
      }
  memcpy(source_initial, source_host, sizeof(source_host));
  memcpy(destination_initial, destination_host, sizeof(destination_host));
  memcpy(roundtrip_initial, source_host, sizeof(roundtrip_initial));
  for (size_t i = 0; i < kSourceStorage; ++i)
    roundtrip_initial[i] = canary_bits;

  CHECK(cudnnCreateTensorDescriptor(&source_desc) == CUDNN_STATUS_SUCCESS,
        "create mixed rank-5 folding source descriptor");
  CHECK(cudnnCreateTensorDescriptor(&destination_desc) == CUDNN_STATUS_SUCCESS,
        "create mixed rank-5 folding destination descriptor");
  CHECK(cudnnSetTensorNdDescriptor(source_desc, data_type, kRank,
                                   source_dimensions, source_strides) ==
            CUDNN_STATUS_SUCCESS,
        "configure mixed rank-5 folding source descriptor");
  CHECK(cudnnSetTensorNdDescriptor(destination_desc, data_type, kRank,
                                   destination_dimensions, destination_strides) ==
            CUDNN_STATUS_SUCCESS,
        "configure mixed rank-5 folding destination descriptor");
  CHECK(cudnnCreateTensorTransformDescriptor(&transform) ==
            CUDNN_STATUS_SUCCESS,
        "create mixed rank-5 folding transform descriptor");
  CHECK(cudnnSetTensorTransformDescriptor(
            transform, kRank, CUDNN_TENSOR_NCHW, NULL, NULL, fold,
            CUDNN_TRANSFORM_FOLD) == CUDNN_STATUS_SUCCESS,
        "configure mixed rank-5 folding transform");
  CHECK(cudaMalloc((void **)&source_data, sizeof(source_host)) == cudaSuccess,
        "allocate mixed rank-5 folding source");
  CHECK(cudaMalloc((void **)&destination_data, sizeof(destination_host)) ==
            cudaSuccess,
        "allocate mixed rank-5 folding destination");
  CHECK(cudaMemcpy(source_data, source_host, sizeof(source_host),
                   cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(destination_data, destination_host,
                       sizeof(destination_host), cudaMemcpyHostToDevice) ==
                cudaSuccess,
        "upload mixed rank-5 folding buffers");
  {
    const cudnnStatus_t status = cudnnTransformTensorEx(
        handle, transform, &one, source_desc, source_data, &zero,
        destination_desc, destination_data);
    if (status != CUDNN_STATUS_SUCCESS)
      fprintf(stderr, "mixed fold %s status=%d %s\n", name, (int)status,
              cudnnGetErrorString(status));
    CHECK(status == CUDNN_STATUS_SUCCESS,
          "launch mixed rank-5 folding transform");
  }
  CHECK(cudaDeviceSynchronize() == cudaSuccess &&
            cudaMemcpy(source_host, source_data, sizeof(source_host),
                       cudaMemcpyDeviceToHost) == cudaSuccess &&
            cudaMemcpy(destination_host, destination_data,
                       sizeof(destination_host), cudaMemcpyDeviceToHost) ==
                cudaSuccess,
        "read mixed rank-5 folding buffers");
  CHECK(memcmp(source_host, source_initial, sizeof(source_host)) == 0,
        "mixed rank-5 folding source remains unchanged");
  for (int c = 0; c < destination_dimensions[1]; ++c) {
    const int source_d = c / 4;
    const int phase = c % 4;
    const int source_h = phase / 2;
    const int source_w = phase % 2;
    const size_t destination_offset = (size_t)c * destination_strides[1];
    const size_t source_offset = (size_t)source_d * source_strides[2] +
        (size_t)source_h * source_strides[3] +
        (size_t)source_w * source_strides[4];
    CHECK(destination_host[destination_offset] == source_initial[source_offset],
          "mixed rank-5 folding logical output");
  }
  for (size_t i = 0; i < kDestinationStorage; ++i) {
    bool logical = false;
    for (int c = 0; c < destination_dimensions[1]; ++c) {
      if ((size_t)c * destination_strides[1] == i) {
        logical = true;
        break;
      }
    }
    CHECK(logical || destination_host[i] == destination_initial[i],
          "mixed rank-5 folding destination stride gap");
  }

  CHECK(cudnnSetTensorTransformDescriptor(
            transform, kRank, CUDNN_TENSOR_NCHW, NULL, NULL, fold,
            CUDNN_TRANSFORM_UNFOLD) == CUDNN_STATUS_SUCCESS,
        "configure mixed rank-5 unfolding transform");
  CHECK(cudaMalloc((void **)&roundtrip_data, sizeof(roundtrip_initial)) ==
            cudaSuccess,
        "allocate mixed rank-5 unfolding destination");
  CHECK(cudaMemcpy(roundtrip_data, roundtrip_initial,
                   sizeof(roundtrip_initial), cudaMemcpyHostToDevice) ==
            cudaSuccess,
        "initialize mixed rank-5 unfolding destination");
  CHECK(cudnnTransformTensorEx(handle, transform, &one, destination_desc,
                               destination_data, &zero, source_desc,
                               roundtrip_data) == CUDNN_STATUS_SUCCESS,
        "launch mixed rank-5 unfolding transform");
  CHECK(cudaDeviceSynchronize() == cudaSuccess &&
            cudaMemcpy(source_host, roundtrip_data, sizeof(source_host),
                       cudaMemcpyDeviceToHost) == cudaSuccess,
        "read mixed rank-5 unfolding destination");
  for (int d = 0; d < source_dimensions[2]; ++d)
    for (int h = 0; h < source_dimensions[3]; ++h)
      for (int w = 0; w < source_dimensions[4]; ++w) {
        const size_t offset = (size_t)d * source_strides[2] +
            (size_t)h * source_strides[3] + (size_t)w * source_strides[4];
        CHECK(source_host[offset] == source_initial[offset],
              "mixed rank-5 unfolding logical output");
      }
  printf("PASS cudnnTransformTensorEx %s rank-5 D/H/W folding and unfolding\n",
         name);
  passed = 1;

cleanup:
  if (roundtrip_data)
    (void)cudaFree(roundtrip_data);
  if (destination_data)
    (void)cudaFree(destination_data);
  if (source_data)
    (void)cudaFree(source_data);
  if (transform)
    (void)cudnnDestroyTensorTransformDescriptor(transform);
  if (destination_desc)
    (void)cudnnDestroyTensorDescriptor(destination_desc);
  if (source_desc)
    (void)cudnnDestroyTensorDescriptor(source_desc);
  return passed;
}

int main(void) {
  cudnnHandle_t handle = NULL;
  cudaStream_t stream = NULL;
  cudnnTensorDescriptor_t src_desc = NULL;
  cudnnTensorDescriptor_t dest_desc = NULL;
  cudnnTensorDescriptor_t packed_desc = NULL;
  cudnnTensorDescriptor_t bad_dest_desc = NULL;
  cudnnTensorTransformDescriptor_t transform = NULL;
  DeviceBuffer src = {0}, dest = {0};
  int passed = 0;
  const float one = 1.0f;
  const float zero = 0.0f;

  CHECK(cudnnCreate(&handle) == CUDNN_STATUS_SUCCESS, "create cuDNN handle");
  CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess,
        "create explicit stream");
  CHECK(cudnnSetStream(handle, stream) == CUDNN_STATUS_SUCCESS,
        "assign explicit stream to cuDNN handle");
  CHECK(make_tensor(&src_desc, kDimensions, kSourceStrides) ==
            CUDNN_STATUS_SUCCESS,
        "create source tensor descriptor");
  CHECK(cudnnCreateTensorDescriptor(&packed_desc) == CUDNN_STATUS_SUCCESS,
        "create packed destination descriptor");
  CHECK(make_tensor(&dest_desc, kPaddedDimensions, kDestinationStrides) ==
            CUDNN_STATUS_SUCCESS,
        "configure custom-stride destination descriptor");
  CHECK(cudnnCreateTensorTransformDescriptor(&transform) ==
            CUDNN_STATUS_SUCCESS,
        "create tensor-transform descriptor");
  CHECK(cudnnSetTensorTransformDescriptor(
            transform, 4, CUDNN_TENSOR_NCHW, kPadBefore, kPadAfter, NULL,
            CUDNN_TRANSFORM_FOLD) == CUDNN_STATUS_SUCCESS,
        "set rank-4 mixed padding and cropping");

  size_t packed_size = 0;
  CHECK(cudnnInitTransformDest(transform, src_desc, packed_desc, &packed_size) ==
            CUDNN_STATUS_SUCCESS,
        "initialize packed destination descriptor");
  cudnnDataType_t packed_type = CUDNN_DATA_DOUBLE;
  int packed_rank = 0;
  int packed_dims[4] = {0};
  int packed_strides[4] = {0};
  CHECK(cudnnGetTensorNdDescriptor(packed_desc, 4, &packed_type, &packed_rank,
                                   packed_dims, packed_strides) ==
            CUDNN_STATUS_SUCCESS,
        "query packed destination descriptor");
  CHECK(packed_type == CUDNN_DATA_FLOAT && packed_rank == 4 &&
            memcmp(packed_dims, kPaddedDimensions, sizeof(kPaddedDimensions)) ==
                0 &&
            packed_size == 24u * sizeof(float),
        "packed destination geometry and size");

  CHECK(buffer_create(&src, kSourceElements), "allocate guarded source buffer");
  CHECK(buffer_create(&dest, kDestinationElements),
        "allocate guarded destination buffer");
  buffer_init_source(&src);
  buffer_clear(&dest);
  CHECK(buffer_upload(&src) && buffer_upload(&dest),
        "upload pad/crop inputs and canaries");

  const float unsupported_alpha = 0.5f;
  CHECK(kTransformTensorExABI(handle, transform, &unsupported_alpha, src_desc,
                              src.device_data, &zero, dest_desc,
                              dest.device_data) == CUDNN_STATUS_NOT_SUPPORTED,
        "reject non-unit alpha in padding/cropping path");
  CHECK(cudaStreamSynchronize(stream) == cudaSuccess && buffer_read(&dest) &&
            check_entire_buffer_canary(&dest, "rejected output"),
        "unsupported transform leaves every output byte unchanged");

  {
    const cudnnStatus_t rank4_status = kTransformTensorExABI(
        handle, transform, &one, src_desc, src.device_data, &zero, dest_desc,
        dest.device_data);
    CHECK(rank4_status == CUDNN_STATUS_SUCCESS,
          "launch rank-4 FP32 transform with mixed pad/crop and strides");
  }
  CHECK(cudaStreamSynchronize(stream) == cudaSuccess && buffer_read(&src) &&
            buffer_read(&dest),
        "synchronize and read pad/crop result");
  CHECK(check_source_unchanged(&src) && check_padded_output(&dest),
        "pad/crop CPU reference, stride gaps, and guards");
  puts("PASS cudnnTransformTensorEx FP32 mixed pad/crop and output strides");

  const int mismatched_dims[4] = {1, 2, 3, 3};
  CHECK(make_tensor(&bad_dest_desc, mismatched_dims, kDestinationStrides) ==
            CUDNN_STATUS_SUCCESS,
        "create mismatched destination descriptor");
  buffer_clear(&dest);
  CHECK(buffer_upload(&dest), "reset output canaries before invalid calls");
  CHECK(kTransformTensorExABI(handle, transform, &one, src_desc, src.device_data,
                              &zero, bad_dest_desc, dest.device_data) ==
            CUDNN_STATUS_BAD_PARAM,
        "reject mismatched pad/crop destination dimensions");
  CHECK(cudaStreamSynchronize(stream) == cudaSuccess && buffer_read(&dest) &&
            check_entire_buffer_canary(&dest, "mismatched-shape output"),
        "shape rejection leaves destination unchanged");
  CHECK(kTransformTensorExABI(handle, transform, &one, src_desc, src.device_data,
                              &zero, dest_desc, src.device_data) ==
            CUDNN_STATUS_BAD_PARAM,
        "reject overlapping source and destination allocations");
  CHECK(cudaStreamSynchronize(stream) == cudaSuccess && buffer_read(&src) &&
            check_source_unchanged(&src),
        "overlap rejection leaves source unchanged");
  puts("PASS cudnnTransformTensorEx rejects invalid dimensions, overlap, and scaling before writes");

  CHECK(cudnnSetTensorTransformDescriptor(
            transform, 4, CUDNN_TENSOR_NCHW, NULL, NULL, NULL,
            CUDNN_TRANSFORM_UNFOLD) == CUDNN_STATUS_SUCCESS,
        "configure unpadded transform");
  buffer_clear(&dest);
  float old_values[kDestinationElements];
  for (size_t i = 0; i < kDestinationElements; ++i)
    old_values[i] = kCanary;
  float *host_dest = dest.host_storage + kGuardElements;
  for (int n = 0; n < kN; ++n)
    for (int c = 0; c < kC; ++c)
      for (int h = 0; h < kH; ++h)
        for (int w = 0; w < kW; ++w) {
          const size_t offset = offset4(kDestinationStrides, n, c, h, w);
          old_values[offset] = (float)(c + h + w + 2);
          host_dest[offset] = old_values[offset];
        }
  CHECK(buffer_upload(&dest), "upload unpadded alpha/beta destination");
  const float alpha = 0.75f;
  const float beta = -0.25f;
  CHECK(kTransformTensorExABI(handle, transform, &alpha, src_desc,
                              src.device_data, &beta, dest_desc,
                              dest.device_data) == CUDNN_STATUS_SUCCESS,
        "launch unpadded TransformTensorEx alpha/beta path");
  CHECK(cudaStreamSynchronize(stream) == cudaSuccess && buffer_read(&dest),
        "synchronize and read unpadded result");
  CHECK(check_scaled_output(&dest, old_values, alpha, beta),
        "unpadded alpha/beta reference, stride gaps, and guards");
  puts("PASS cudnnTransformTensorEx no-padding alpha/beta path");
  CHECK(run_rank5_no_padding(handle),
        "rank-5 no-padding alpha/beta reference and stride gaps");
  CHECK(run_rank5_padding(handle),
        "rank-5 mixed pad/crop reference and stride gaps");
  CHECK(run_rank5_folding(handle),
        "rank-5 H/W folding reference and stride gaps");
  CHECK(run_rank5_folding_mixed(handle, CUDNN_DATA_HALF, "FP16"),
        "rank-5 FP16 D/H/W folding and stride gaps");
  CHECK(run_rank5_folding_mixed(handle, CUDNN_DATA_BFLOAT16, "BF16"),
        "rank-5 BF16 D/H/W folding and stride gaps");
  passed = 1;

cleanup:
  buffer_destroy(&dest);
  buffer_destroy(&src);
  if (transform)
    (void)cudnnDestroyTensorTransformDescriptor(transform);
  if (bad_dest_desc)
    (void)cudnnDestroyTensorDescriptor(bad_dest_desc);
  if (dest_desc)
    (void)cudnnDestroyTensorDescriptor(dest_desc);
  if (packed_desc)
    (void)cudnnDestroyTensorDescriptor(packed_desc);
  if (src_desc)
    (void)cudnnDestroyTensorDescriptor(src_desc);
  if (stream)
    (void)cudaStreamDestroy(stream);
  if (handle)
    (void)cudnnDestroy(handle);
  return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
