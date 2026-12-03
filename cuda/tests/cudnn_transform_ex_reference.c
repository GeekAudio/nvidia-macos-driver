/*
 * CPU-only regression for the Legacy TensorTransform descriptor and padding
 * path. It includes the production implementation and supplies fake tensor,
 * stream, and device-memory helpers so the geometry/copy logic can run without
 * CUDA hardware. This is not a GPU kernel/runtime test.
 */
#include <cudnn.h>

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct cudnnTensorStruct {
  int rank;
  int dimensions[5];
  int strides[5];
  cudnnDataType_t data_type;
  cudnnTensorFormat_t format;
  bool configured;
};

#include "../cudnn_transform_ex.c"

#define REQUIRE(condition, message)                                            \
  do {                                                                         \
    if (!(condition)) {                                                        \
      fprintf(stderr, "FAIL: %s (line %d)\n", message, __LINE__);             \
      return 0;                                                                \
    }                                                                          \
  } while (0)

static const float kCanary = -8123.25f;

static size_t tensor_span_elements(const cudnnTensorDescriptor_t desc) {
  size_t last = 0;
  for (int axis = 0; axis < desc->rank; ++axis) {
    if (desc->dimensions[axis] <= 0 || desc->strides[axis] <= 0)
      return 0;
    last += (size_t)(desc->dimensions[axis] - 1) *
            (size_t)desc->strides[axis];
  }
  return last + 1u;
}

static size_t tensor_offset4(const cudnnTensorDescriptor_t desc, int n, int c,
                             int h, int w) {
  return (size_t)n * (size_t)desc->strides[0] +
         (size_t)c * (size_t)desc->strides[1] +
         (size_t)h * (size_t)desc->strides[2] +
         (size_t)w * (size_t)desc->strides[3];
}

cudnnStatus_t nvk_cudnn_pooling_internal_require_owner(void) {
  return CUDNN_STATUS_SUCCESS;
}

cudnnStatus_t nvk_cudnn_pooling_internal_validate_handle(cudnnHandle_t handle) {
  return handle ? CUDNN_STATUS_SUCCESS : CUDNN_STATUS_BAD_PARAM;
}

cudnnStatus_t nvk_cudnn_pooling_internal_tensor_view(
    cudnnTensorDescriptor_t candidate,
    nvk_cudnn_pooling_tensor_view *view) {
  if (!candidate || !candidate->configured || !view)
    return CUDNN_STATUS_BAD_PARAM;
  memset(view, 0, sizeof(*view));
  view->rank = candidate->rank;
  view->dimensions[0] = candidate->dimensions[0];
  view->dimensions[1] = candidate->dimensions[1];
  view->strides[0] = candidate->strides[0];
  view->strides[1] = candidate->strides[1];
  if (candidate->rank == 4) {
    view->dimensions[2] = 1;
    view->dimensions[3] = candidate->dimensions[2];
    view->dimensions[4] = candidate->dimensions[3];
    view->strides[2] = 0;
    view->strides[3] = candidate->strides[2];
    view->strides[4] = candidate->strides[3];
  }
  view->data_type = candidate->data_type;
  view->format = candidate->format;
  return CUDNN_STATUS_SUCCESS;
}

cudnnStatus_t nvk_cudnn_pooling_internal_tensor_span(
    cudnnTensorDescriptor_t candidate, bool require_nonoverlapping,
    size_t *span_bytes) {
  (void)require_nonoverlapping;
  if (!candidate || !candidate->configured || !span_bytes)
    return CUDNN_STATUS_BAD_PARAM;
  const size_t elements = tensor_span_elements(candidate);
  if (elements == 0)
    return CUDNN_STATUS_BAD_PARAM;
  *span_bytes = elements * sizeof(float);
  return CUDNN_STATUS_SUCCESS;
}

cudnnStatus_t nvk_cudnn_pooling_internal_validate_device_span(
    const void *pointer, size_t bytes) {
  return pointer && bytes ? CUDNN_STATUS_SUCCESS : CUDNN_STATUS_BAD_PARAM;
}

bool nvk_cudnn_pooling_internal_ranges_overlap(const void *left,
                                               size_t left_size,
                                               const void *right,
                                               size_t right_size) {
  const uintptr_t left_begin = (uintptr_t)left;
  const uintptr_t right_begin = (uintptr_t)right;
  if (left_size > UINTPTR_MAX - left_begin ||
      right_size > UINTPTR_MAX - right_begin)
    return true;
  return left_begin < right_begin + right_size &&
         right_begin < left_begin + left_size;
}

void nvk_cudnn_error_record(cudnnStatus_t status, const char *operation,
                            const char *detail) {
  (void)status;
  (void)operation;
  (void)detail;
}

cudnnStatus_t cudnnCreateTensorDescriptor(cudnnTensorDescriptor_t *out) {
  if (!out)
    return CUDNN_STATUS_BAD_PARAM;
  *out = (cudnnTensorDescriptor_t)calloc(1, sizeof(**out));
  return *out ? CUDNN_STATUS_SUCCESS : CUDNN_STATUS_ALLOC_FAILED;
}

cudnnStatus_t cudnnDestroyTensorDescriptor(cudnnTensorDescriptor_t desc) {
  if (!desc)
    return CUDNN_STATUS_BAD_PARAM;
  free(desc);
  return CUDNN_STATUS_SUCCESS;
}

cudnnStatus_t cudnnSetTensorNdDescriptor(
    cudnnTensorDescriptor_t desc, cudnnDataType_t type, int rank,
    const int dimensions[], const int strides[]) {
  if (!desc || !dimensions || !strides || rank != 4 ||
      type != CUDNN_DATA_FLOAT)
    return CUDNN_STATUS_BAD_PARAM;
  for (int axis = 0; axis < rank; ++axis) {
    if (dimensions[axis] <= 0 || strides[axis] <= 0)
      return CUDNN_STATUS_BAD_PARAM;
  }
  desc->rank = rank;
  memcpy(desc->dimensions, dimensions, (size_t)rank * sizeof(int));
  memcpy(desc->strides, strides, (size_t)rank * sizeof(int));
  desc->data_type = type;
  desc->format = CUDNN_TENSOR_NCHW;
  desc->configured = true;
  return CUDNN_STATUS_SUCCESS;
}

cudnnStatus_t cudnnSetTensorNdDescriptorEx(
    cudnnTensorDescriptor_t desc, cudnnTensorFormat_t format,
    cudnnDataType_t type, int rank, const int dimensions[]) {
  if (!desc || !dimensions || rank != 4 || type != CUDNN_DATA_FLOAT ||
      (format != CUDNN_TENSOR_NCHW && format != CUDNN_TENSOR_NHWC))
    return CUDNN_STATUS_BAD_PARAM;
  int strides[4];
  if (format == CUDNN_TENSOR_NCHW) {
    strides[3] = 1;
    strides[2] = dimensions[3];
    strides[1] = dimensions[2] * strides[2];
    strides[0] = dimensions[1] * strides[1];
  } else {
    strides[1] = 1;
    strides[3] = dimensions[1];
    strides[2] = dimensions[3] * strides[3];
    strides[0] = dimensions[2] * strides[2];
  }
  cudnnStatus_t status = cudnnSetTensorNdDescriptor(desc, type, rank,
                                                    dimensions, strides);
  if (status == CUDNN_STATUS_SUCCESS)
    desc->format = format;
  return status;
}

cudnnStatus_t cudnnGetTensorNdDescriptor(
    const cudnnTensorDescriptor_t desc, int capacity,
    cudnnDataType_t *type, int *rank, int dimensions[], int strides[]) {
  if (!desc || !desc->configured || capacity < desc->rank || !type || !rank ||
      !dimensions || !strides)
    return CUDNN_STATUS_BAD_PARAM;
  *type = desc->data_type;
  *rank = desc->rank;
  memcpy(dimensions, desc->dimensions, (size_t)desc->rank * sizeof(int));
  memcpy(strides, desc->strides, (size_t)desc->rank * sizeof(int));
  return CUDNN_STATUS_SUCCESS;
}

cudnnStatus_t cudnnGetTensorSizeInBytes(const cudnnTensorDescriptor_t desc,
                                        size_t *size) {
  if (!desc || !desc->configured || !size)
    return CUDNN_STATUS_BAD_PARAM;
  *size = tensor_span_elements(desc) * sizeof(float);
  return CUDNN_STATUS_SUCCESS;
}

cudnnStatus_t cudnnSetTensor(cudnnHandle_t handle,
                             const cudnnTensorDescriptor_t desc, void *data,
                             const void *value) {
  if (!handle || !desc || !desc->configured || !data || !value ||
      desc->rank != 4)
    return CUDNN_STATUS_BAD_PARAM;
  float scalar;
  memcpy(&scalar, value, sizeof(scalar));
  float *output = (float *)data;
  for (int n = 0; n < desc->dimensions[0]; ++n)
    for (int c = 0; c < desc->dimensions[1]; ++c)
      for (int h = 0; h < desc->dimensions[2]; ++h)
        for (int w = 0; w < desc->dimensions[3]; ++w)
          output[tensor_offset4(desc, n, c, h, w)] = scalar;
  return CUDNN_STATUS_SUCCESS;
}

cudnnStatus_t cudnnTransformTensor(
    cudnnHandle_t handle, const void *alpha,
    const cudnnTensorDescriptor_t src_desc, const void *src_data,
    const void *beta, const cudnnTensorDescriptor_t dest_desc,
    void *dest_data) {
  if (!handle || !alpha || !beta || !src_desc || !dest_desc || !src_data ||
      !dest_data || !src_desc->configured || !dest_desc->configured ||
      src_desc->rank != 4 || dest_desc->rank != 4 ||
      src_desc->data_type != dest_desc->data_type)
    return CUDNN_STATUS_BAD_PARAM;
  for (int axis = 0; axis < 4; ++axis) {
    if (src_desc->dimensions[axis] != dest_desc->dimensions[axis])
      return CUDNN_STATUS_BAD_PARAM;
  }
  const size_t src_span = tensor_span_elements(src_desc) * sizeof(float);
  const size_t dest_span = tensor_span_elements(dest_desc) * sizeof(float);
  if (nvk_cudnn_pooling_internal_ranges_overlap(src_data, src_span, dest_data,
                                                 dest_span))
    return CUDNN_STATUS_BAD_PARAM;
  float scale_src;
  float scale_dest;
  memcpy(&scale_src, alpha, sizeof(scale_src));
  memcpy(&scale_dest, beta, sizeof(scale_dest));
  const float *input = (const float *)src_data;
  float *output = (float *)dest_data;
  for (int n = 0; n < src_desc->dimensions[0]; ++n)
    for (int c = 0; c < src_desc->dimensions[1]; ++c)
      for (int h = 0; h < src_desc->dimensions[2]; ++h)
        for (int w = 0; w < src_desc->dimensions[3]; ++w) {
          const size_t x = tensor_offset4(src_desc, n, c, h, w);
          const size_t y = tensor_offset4(dest_desc, n, c, h, w);
          output[y] = scale_src * input[x] + scale_dest * output[y];
        }
  return CUDNN_STATUS_SUCCESS;
}

static int set_tensor4(cudnnTensorDescriptor_t *out,
                       const int dimensions[4], const int strides[4]) {
  return cudnnCreateTensorDescriptor(out) == CUDNN_STATUS_SUCCESS &&
         cudnnSetTensorNdDescriptor(*out, CUDNN_DATA_FLOAT, 4, dimensions,
                                    strides) == CUDNN_STATUS_SUCCESS;
}

static float input_value(int n, int c, int h, int w) {
  return (float)(100 * n + 10 * c + 2 * h + w + 1);
}

static int run_padded_strided_case(void) {
  const int src_dims[4] = {1, 2, 3, 4};
  const int src_strides[4] = {100, 40, 8, 1};
  const int dest_dims[4] = {1, 2, 3, 4};
  const int dest_strides[4] = {100, 1, 20, 3};
  const int32_t pad_before[4] = {0, 0, 1, -1};
  const int32_t pad_after[4] = {0, 0, -1, 1};
  cudnnHandle_t handle = (cudnnHandle_t)(uintptr_t)1u;
  cudnnTensorDescriptor_t src_desc = NULL;
  cudnnTensorDescriptor_t dest_desc = NULL;
  cudnnTensorDescriptor_t initialized_desc = NULL;
  cudnnTensorTransformDescriptor_t transform = NULL;
  REQUIRE(set_tensor4(&src_desc, src_dims, src_strides),
          "create independent-stride source descriptor");
  REQUIRE(set_tensor4(&dest_desc, dest_dims, dest_strides),
          "create independent-stride destination descriptor");
  REQUIRE(cudnnCreateTensorDescriptor(&initialized_desc) ==
              CUDNN_STATUS_SUCCESS,
          "create InitTransformDest output descriptor");
  REQUIRE(cudnnCreateTensorTransformDescriptor(&transform) ==
              CUDNN_STATUS_SUCCESS,
          "create transform descriptor");
  REQUIRE(cudnnSetTensorTransformDescriptor(
              transform, 4, CUDNN_TENSOR_NCHW, pad_before, pad_after, NULL,
              CUDNN_TRANSFORM_FOLD) == CUDNN_STATUS_SUCCESS,
          "set padding parameters");

  size_t initialized_size = 0;
  REQUIRE(cudnnInitTransformDest(transform, src_desc, initialized_desc,
                                 &initialized_size) == CUDNN_STATUS_SUCCESS,
          "initialize packed destination descriptor");
  cudnnDataType_t initialized_type = CUDNN_DATA_DOUBLE;
  int initialized_rank = 0;
  int initialized_dims[4] = {0};
  int initialized_strides[4] = {0};
  REQUIRE(cudnnGetTensorNdDescriptor(initialized_desc, 4, &initialized_type,
                                     &initialized_rank, initialized_dims,
                                     initialized_strides) ==
              CUDNN_STATUS_SUCCESS,
          "query initialized destination");
  REQUIRE(initialized_rank == 4 && initialized_type == CUDNN_DATA_FLOAT &&
              initialized_dims[0] == 1 && initialized_dims[1] == 2 &&
              initialized_dims[2] == 3 && initialized_dims[3] == 4 &&
              initialized_size == 24u * sizeof(float),
          "InitTransformDest produces packed pad/crop shape and byte size");

  float src_storage[72];
  float dest_storage[90];
  for (size_t i = 0; i < sizeof(src_storage) / sizeof(src_storage[0]); ++i)
    src_storage[i] = kCanary;
  for (size_t i = 0; i < sizeof(dest_storage) / sizeof(dest_storage[0]); ++i)
    dest_storage[i] = kCanary;
  float *src_data = src_storage + 4;
  float *dest_data = dest_storage + 5;
  for (int c = 0; c < src_dims[1]; ++c)
    for (int h = 0; h < src_dims[2]; ++h)
      for (int w = 0; w < src_dims[3]; ++w)
        src_data[tensor_offset4(src_desc, 0, c, h, w)] =
            input_value(0, c, h, w);

  const float one = 1.0f;
  const float zero = 0.0f;
  const float unsupported_alpha = 2.0f;
  REQUIRE(cudnnTransformTensorEx(handle, transform, &unsupported_alpha,
                                 src_desc, src_data, &zero, dest_desc,
                                 dest_data) == CUDNN_STATUS_NOT_SUPPORTED,
          "padded transforms reject non-unit alpha before writing");
  REQUIRE(dest_data[0] == kCanary && dest_data[23] == kCanary,
          "unsupported scaling leaves destination unchanged");
  REQUIRE(cudnnTransformTensorEx(handle, transform, &one, src_desc, src_data,
                                 &zero, dest_desc, dest_data) ==
              CUDNN_STATUS_SUCCESS,
          "copy FP32 input into padded output with independent strides");

  bool occupied[80] = {false};
  for (int c = 0; c < dest_dims[1]; ++c) {
    for (int h = 0; h < dest_dims[2]; ++h) {
      for (int w = 0; w < dest_dims[3]; ++w) {
        const size_t offset = tensor_offset4(dest_desc, 0, c, h, w);
        occupied[offset] = true;
        float expected = 0.0f;
        if (h >= 1 && h < 3 && w >= 0 && w < 3) {
          expected = input_value(0, c, h - 1, w + 1);
        }
        if (dest_data[offset] != expected) {
          fprintf(stderr, "padded output mismatch at c=%d h=%d w=%d\n", c,
                  h, w);
          return 0;
        }
      }
    }
  }
  for (size_t i = 0; i < sizeof(occupied) / sizeof(occupied[0]); ++i) {
    if (!occupied[i] && dest_data[i] != kCanary) {
      fprintf(stderr, "destination stride gap changed at element %zu\n", i);
      return 0;
    }
  }
  for (size_t i = 0; i < 5; ++i) {
    REQUIRE(dest_storage[i] == kCanary && dest_storage[85 + i] == kCanary,
            "destination guards survive transform");
  }
  REQUIRE(src_storage[3] == kCanary && src_storage[64] == kCanary,
          "source outer canaries survive transform");

  cudnnTensorFormat_t queried_format = CUDNN_TENSOR_NHWC;
  cudnnFoldingDirection_t queried_direction = CUDNN_TRANSFORM_UNFOLD;
  int32_t queried_before[4] = {0};
  int32_t queried_after[4] = {0};
  uint32_t queried_fold[2] = {99, 99};
  REQUIRE(cudnnGetTensorTransformDescriptor(
              transform, 4, &queried_format, queried_before, queried_after,
              queried_fold, &queried_direction) == CUDNN_STATUS_SUCCESS,
          "get transform descriptor settings");
  REQUIRE(queried_format == CUDNN_TENSOR_NCHW &&
              queried_direction == CUDNN_TRANSFORM_FOLD &&
              queried_before[2] == 1 && queried_before[3] == -1 &&
              queried_after[2] == -1 &&
              queried_after[3] == 1 &&
              queried_fold[0] == 0 && queried_fold[1] == 0,
          "descriptor getter returns stored padding/folding values");

  REQUIRE(cudnnDestroyTensorTransformDescriptor(transform) ==
              CUDNN_STATUS_SUCCESS,
          "destroy transform descriptor");
  REQUIRE(cudnnDestroyTensorDescriptor(initialized_desc) ==
              CUDNN_STATUS_SUCCESS,
          "destroy initialized descriptor");
  REQUIRE(cudnnDestroyTensorDescriptor(dest_desc) == CUDNN_STATUS_SUCCESS,
          "destroy destination descriptor");
  REQUIRE(cudnnDestroyTensorDescriptor(src_desc) == CUDNN_STATUS_SUCCESS,
          "destroy source descriptor");
  return 1;
}

static int run_unpadded_scaling_case(void) {
  const int dims[4] = {1, 2, 2, 2};
  const int src_strides[4] = {36, 12, 4, 1};
  const int dest_strides[4] = {32, 1, 8, 2};
  cudnnTensorDescriptor_t src_desc = NULL;
  cudnnTensorDescriptor_t dest_desc = NULL;
  cudnnTensorTransformDescriptor_t transform = NULL;
  REQUIRE(set_tensor4(&src_desc, dims, src_strides), "create source tensor");
  REQUIRE(set_tensor4(&dest_desc, dims, dest_strides),
          "create destination tensor");
  REQUIRE(cudnnCreateTensorTransformDescriptor(&transform) ==
              CUDNN_STATUS_SUCCESS,
          "create unpadded transform descriptor");
  REQUIRE(cudnnSetTensorTransformDescriptor(
              transform, 4, CUDNN_TENSOR_NCHW, NULL, NULL, NULL,
              CUDNN_TRANSFORM_UNFOLD) == CUDNN_STATUS_SUCCESS,
          "set no-padding transform");

  float src_storage[48];
  float dest_storage[32];
  for (size_t i = 0; i < 48; ++i)
    src_storage[i] = kCanary;
  for (size_t i = 0; i < 32; ++i)
    dest_storage[i] = kCanary;
  float *src = src_storage + 2;
  float *dest = dest_storage + 3;
  for (int c = 0; c < 2; ++c)
    for (int h = 0; h < 2; ++h)
      for (int w = 0; w < 2; ++w) {
        src[tensor_offset4(src_desc, 0, c, h, w)] =
            input_value(0, c, h, w);
        dest[tensor_offset4(dest_desc, 0, c, h, w)] = 7.0f;
      }
  const float alpha = 2.0f;
  const float beta = -0.5f;
  REQUIRE(cudnnTransformTensorEx((cudnnHandle_t)(uintptr_t)1u, transform,
                                 &alpha, src_desc, src, &beta, dest_desc,
                                 dest) == CUDNN_STATUS_SUCCESS,
          "unpadded TransformTensorEx delegates alpha/beta conversion");
  for (int c = 0; c < 2; ++c)
    for (int h = 0; h < 2; ++h)
      for (int w = 0; w < 2; ++w) {
        const float expected =
            alpha * input_value(0, c, h, w) + beta * 7.0f;
        REQUIRE(dest[tensor_offset4(dest_desc, 0, c, h, w)] == expected,
                "no-padding scale matches CPU reference");
      }

  REQUIRE(cudnnDestroyTensorTransformDescriptor(transform) ==
              CUDNN_STATUS_SUCCESS,
          "destroy unpadded transform descriptor");
  REQUIRE(cudnnDestroyTensorDescriptor(dest_desc) == CUDNN_STATUS_SUCCESS,
          "destroy no-padding destination");
  REQUIRE(cudnnDestroyTensorDescriptor(src_desc) == CUDNN_STATUS_SUCCESS,
          "destroy no-padding source");
  return 1;
}

static int run_unsupported_and_bad_parameter_cases(void) {
  const int dims[4] = {1, 1, 2, 2};
  const int strides[4] = {4, 4, 2, 1};
  const int32_t before[4] = {0, 0, 0, 0};
  const int32_t after[4] = {0, 0, 1, 1};
  const uint32_t folds[2] = {1, 2};
  cudnnTensorDescriptor_t tensor = NULL;
  cudnnTensorDescriptor_t dest = NULL;
  cudnnTensorTransformDescriptor_t transform = NULL;
  REQUIRE(set_tensor4(&tensor, dims, strides), "create folding source");
  REQUIRE(cudnnCreateTensorDescriptor(&dest) == CUDNN_STATUS_SUCCESS,
          "create folding destination");
  REQUIRE(cudnnCreateTensorTransformDescriptor(&transform) ==
              CUDNN_STATUS_SUCCESS,
          "create folding transform descriptor");
  REQUIRE(cudnnSetTensorTransformDescriptor(
              transform, 4, CUDNN_TENSOR_NCHW, before, after, folds,
              CUDNN_TRANSFORM_FOLD) == CUDNN_STATUS_SUCCESS,
          "store fold settings without claiming fold support");
  size_t size = 0;
  REQUIRE(cudnnInitTransformDest(transform, tensor, dest, &size) ==
              CUDNN_STATUS_NOT_SUPPORTED,
          "folding InitTransformDest reports unsupported");
  REQUIRE(cudnnSetTensorTransformDescriptor(
              transform, 2, CUDNN_TENSOR_NCHW, NULL, NULL, NULL,
              CUDNN_TRANSFORM_FOLD) == CUDNN_STATUS_BAD_PARAM,
          "reject rank below official minimum");
  REQUIRE(cudnnSetTensorTransformDescriptor(
              transform, 4, CUDNN_TENSOR_NCHW, after, before, NULL,
              (cudnnFoldingDirection_t)9) == CUDNN_STATUS_BAD_PARAM,
          "reject invalid folding direction");
  REQUIRE(cudnnSetTensorTransformDescriptor(
              transform, 4, CUDNN_TENSOR_NCHW, NULL, NULL, NULL,
              CUDNN_TRANSFORM_FOLD) == CUDNN_STATUS_SUCCESS,
          "replace descriptor with no-padding settings");

  cudnnTensorDescriptor_t unpadded_dest = NULL;
  REQUIRE(set_tensor4(&unpadded_dest, dims, strides),
          "create matching no-padding output");
  float values[4] = {1, 2, 3, 4};
  float output[4] = {9, 9, 9, 9};
  const float one = 1.0f;
  const float zero = 0.0f;
  REQUIRE(cudnnTransformTensorEx((cudnnHandle_t)(uintptr_t)1u, transform,
                                 &one, tensor, values, &zero, unpadded_dest,
                                 values) == CUDNN_STATUS_BAD_PARAM,
          "reject overlapping source/destination in delegated path");
  REQUIRE(cudnnTransformTensorEx((cudnnHandle_t)(uintptr_t)1u, transform,
                                 &one, tensor, values, &zero, unpadded_dest,
                                 output) == CUDNN_STATUS_SUCCESS,
          "no-padding transform accepts distinct tensors");

  REQUIRE(cudnnDestroyTensorTransformDescriptor(transform) ==
              CUDNN_STATUS_SUCCESS,
          "destroy unsupported transform descriptor");
  REQUIRE(cudnnDestroyTensorDescriptor(unpadded_dest) == CUDNN_STATUS_SUCCESS,
          "destroy distinct no-padding destination");
  REQUIRE(cudnnDestroyTensorDescriptor(dest) == CUDNN_STATUS_SUCCESS,
          "destroy folding destination");
  REQUIRE(cudnnDestroyTensorDescriptor(tensor) == CUDNN_STATUS_SUCCESS,
          "destroy folding source");
  return 1;
}

int main(void) {
  if (!run_padded_strided_case() || !run_unpadded_scaling_case() ||
      !run_unsupported_and_bad_parameter_cases())
    return 1;
  puts("PASS: CPU-only Legacy TensorTransform descriptor and reference cases");
  return 0;
}
