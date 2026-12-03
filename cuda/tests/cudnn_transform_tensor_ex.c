#include <cuda_runtime_api.h>
#include <cudnn.h>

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

  CHECK(kTransformTensorExABI(handle, transform, &one, src_desc, src.device_data,
                              &zero, dest_desc, dest.device_data) ==
            CUDNN_STATUS_SUCCESS,
        "launch rank-4 FP32 transform with mixed pad/crop and strides");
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
