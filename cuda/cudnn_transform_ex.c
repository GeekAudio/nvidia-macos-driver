#define _DARWIN_C_SOURCE 1
#include "cudnn_error_internal.h"
#include "cudnn_pooling_internal.h"

#include <limits.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define NVK_CUDNN_TRANSFORM_MAX_DIMS 8u

struct cudnnTensorTransformStruct {
  pthread_t owner;
  uint32_t nb_dims;
  cudnnTensorFormat_t dest_format;
  int32_t pad_before[NVK_CUDNN_TRANSFORM_MAX_DIMS];
  int32_t pad_after[NVK_CUDNN_TRANSFORM_MAX_DIMS];
  uint32_t fold[NVK_CUDNN_TRANSFORM_MAX_DIMS - 2u];
  cudnnFoldingDirection_t direction;
  bool configured;
  struct cudnnTensorTransformStruct *next;
};

static cudnnTensorTransformDescriptor_t g_transform_descriptors;

static cudnnTensorTransformDescriptor_t find_transform_descriptor(
    cudnnTensorTransformDescriptor_t candidate) {
  for (cudnnTensorTransformDescriptor_t item = g_transform_descriptors; item;
       item = item->next) {
    if (item == candidate)
      return item;
  }
  return NULL;
}

static cudnnStatus_t validate_transform_descriptor(
    cudnnTensorTransformDescriptor_t candidate,
    cudnnTensorTransformDescriptor_t *descriptor_out) {
  cudnnStatus_t status = nvk_cudnn_pooling_internal_require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    return status;

  cudnnTensorTransformDescriptor_t descriptor =
      find_transform_descriptor(candidate);
  if (!descriptor || !pthread_equal(descriptor->owner, pthread_self()))
    return CUDNN_STATUS_BAD_PARAM;
  if (descriptor_out)
    *descriptor_out = descriptor;
  return CUDNN_STATUS_SUCCESS;
}

static bool transform_has_padding(
    const cudnnTensorTransformDescriptor_t descriptor) {
  for (uint32_t axis = 0; axis < descriptor->nb_dims; ++axis) {
    if (descriptor->pad_before[axis] != 0 || descriptor->pad_after[axis] != 0)
      return true;
  }
  return false;
}

static bool transform_has_folding(
    const cudnnTensorTransformDescriptor_t descriptor) {
  for (uint32_t axis = 0; axis + 2u < descriptor->nb_dims; ++axis) {
    if (descriptor->fold[axis] > 1u)
      return true;
  }
  return false;
}

static int transform_rank4_dimension(
    const nvk_cudnn_pooling_tensor_view *tensor, uint32_t axis) {
  static const uint32_t kRank4Axes[4] = {0u, 1u, 3u, 4u};
  return tensor->dimensions[kRank4Axes[axis]];
}

static int transform_rank4_stride(
    const nvk_cudnn_pooling_tensor_view *tensor, uint32_t axis) {
  static const uint32_t kRank4Axes[4] = {0u, 1u, 3u, 4u};
  return tensor->strides[kRank4Axes[axis]];
}

static uint64_t transform_crop_before(
    const cudnnTensorTransformDescriptor_t descriptor, uint32_t axis) {
  const int64_t padding = descriptor->pad_before[axis];
  return padding < 0 ? (uint64_t)(-padding) : 0u;
}

static uint64_t transform_crop_after(
    const cudnnTensorTransformDescriptor_t descriptor, uint32_t axis) {
  const int64_t padding = descriptor->pad_after[axis];
  return padding < 0 ? (uint64_t)(-padding) : 0u;
}

static uint64_t transform_positive_pad_before(
    const cudnnTensorTransformDescriptor_t descriptor, uint32_t axis) {
  const int64_t padding = descriptor->pad_before[axis];
  return padding > 0 ? (uint64_t)padding : 0u;
}

static bool transform_checked_offset_bytes(
    const cudnnTensorTransformDescriptor_t descriptor,
    const nvk_cudnn_pooling_tensor_view *tensor, bool source,
    size_t *offset_bytes) {
  uint64_t offset_elements = 0;
  for (uint32_t axis = 0; axis < descriptor->nb_dims; ++axis) {
    const uint64_t start = source
                               ? transform_crop_before(descriptor, axis)
                               : transform_positive_pad_before(descriptor,
                                                               axis);
    const uint64_t stride = (uint32_t)transform_rank4_stride(tensor, axis);
    if (stride != 0 && start > (UINT64_MAX - offset_elements) / stride)
      return false;
    offset_elements += start * stride;
  }
  if (offset_elements > SIZE_MAX / sizeof(float))
    return false;
  *offset_bytes = (size_t)offset_elements * sizeof(float);
  return true;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnCreateTensorTransformDescriptor(
    cudnnTensorTransformDescriptor_t *out) {
  cudnnStatus_t status = nvk_cudnn_pooling_internal_require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (!out) {
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    goto done;
  }

  cudnnTensorTransformDescriptor_t descriptor =
      (cudnnTensorTransformDescriptor_t)calloc(1, sizeof(*descriptor));
  if (!descriptor) {
    status = CUDNN_STATUS_ALLOC_FAILED;
    goto done;
  }
  descriptor->owner = pthread_self();
  descriptor->dest_format = CUDNN_TENSOR_NCHW;
  descriptor->direction = CUDNN_TRANSFORM_FOLD;
  descriptor->next = g_transform_descriptors;
  g_transform_descriptors = descriptor;
  *out = descriptor;
  status = CUDNN_STATUS_SUCCESS;

done:
  nvk_cudnn_error_record(status, "cudnnCreateTensorTransformDescriptor", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSetTensorTransformDescriptor(
    cudnnTensorTransformDescriptor_t candidate, const uint32_t nb_dims,
    const cudnnTensorFormat_t dest_format, const int32_t pad_before[],
    const int32_t pad_after[], const uint32_t fold[],
    const cudnnFoldingDirection_t direction) {
  cudnnTensorTransformDescriptor_t descriptor = NULL;
  cudnnStatus_t status = validate_transform_descriptor(candidate, &descriptor);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (nb_dims < 3u || nb_dims > NVK_CUDNN_TRANSFORM_MAX_DIMS ||
      (direction != CUDNN_TRANSFORM_FOLD &&
       direction != CUDNN_TRANSFORM_UNFOLD)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  if (dest_format != CUDNN_TENSOR_NCHW && dest_format != CUDNN_TENSOR_NHWC) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }

  int32_t before_copy[NVK_CUDNN_TRANSFORM_MAX_DIMS] = {0};
  int32_t after_copy[NVK_CUDNN_TRANSFORM_MAX_DIMS] = {0};
  uint32_t fold_copy[NVK_CUDNN_TRANSFORM_MAX_DIMS - 2u] = {0};
  for (uint32_t axis = 0; axis < nb_dims; ++axis) {
    before_copy[axis] = pad_before ? pad_before[axis] : 0;
    after_copy[axis] = pad_after ? pad_after[axis] : 0;
  }
  for (uint32_t axis = 0; axis + 2u < nb_dims; ++axis)
    fold_copy[axis] = fold ? fold[axis] : 0u;

  descriptor->nb_dims = nb_dims;
  descriptor->dest_format = dest_format;
  memcpy(descriptor->pad_before, before_copy, sizeof(before_copy));
  memcpy(descriptor->pad_after, after_copy, sizeof(after_copy));
  memcpy(descriptor->fold, fold_copy, sizeof(fold_copy));
  descriptor->direction = direction;
  descriptor->configured = true;
  status = CUDNN_STATUS_SUCCESS;

done:
  nvk_cudnn_error_record(status, "cudnnSetTensorTransformDescriptor", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetTensorTransformDescriptor(
    cudnnTensorTransformDescriptor_t candidate, uint32_t nb_dims_requested,
    cudnnTensorFormat_t *dest_format, int32_t pad_before[],
    int32_t pad_after[], uint32_t fold[], cudnnFoldingDirection_t *direction) {
  cudnnTensorTransformDescriptor_t descriptor = NULL;
  cudnnStatus_t status = validate_transform_descriptor(candidate, &descriptor);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (!descriptor->configured || nb_dims_requested < 3u ||
      nb_dims_requested > NVK_CUDNN_TRANSFORM_MAX_DIMS) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }

  if (dest_format)
    *dest_format = descriptor->dest_format;
  if (direction)
    *direction = descriptor->direction;
  if (pad_before) {
    memset(pad_before, 0, (size_t)nb_dims_requested * sizeof(*pad_before));
    const uint32_t count = nb_dims_requested < descriptor->nb_dims
                               ? nb_dims_requested
                               : descriptor->nb_dims;
    memcpy(pad_before, descriptor->pad_before,
           (size_t)count * sizeof(*pad_before));
  }
  if (pad_after) {
    memset(pad_after, 0, (size_t)nb_dims_requested * sizeof(*pad_after));
    const uint32_t count = nb_dims_requested < descriptor->nb_dims
                               ? nb_dims_requested
                               : descriptor->nb_dims;
    memcpy(pad_after, descriptor->pad_after,
           (size_t)count * sizeof(*pad_after));
  }
  if (fold) {
    const uint32_t fold_count = nb_dims_requested - 2u;
    memset(fold, 0, (size_t)fold_count * sizeof(*fold));
    const uint32_t configured_count = descriptor->nb_dims - 2u;
    const uint32_t count = fold_count < configured_count ? fold_count
                                                          : configured_count;
    memcpy(fold, descriptor->fold, (size_t)count * sizeof(*fold));
  }
  status = CUDNN_STATUS_SUCCESS;

done:
  nvk_cudnn_error_record(status, "cudnnGetTensorTransformDescriptor", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnDestroyTensorTransformDescriptor(
    cudnnTensorTransformDescriptor_t candidate) {
  cudnnStatus_t status = nvk_cudnn_pooling_internal_require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  cudnnTensorTransformDescriptor_t *link = &g_transform_descriptors;
  while (*link && *link != candidate)
    link = &(*link)->next;
  if (!*link || !pthread_equal((*link)->owner, pthread_self())) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  cudnnTensorTransformDescriptor_t descriptor = *link;
  *link = descriptor->next;
  free(descriptor);
  status = CUDNN_STATUS_SUCCESS;

done:
  nvk_cudnn_error_record(status, "cudnnDestroyTensorTransformDescriptor", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnInitTransformDest(
    const cudnnTensorTransformDescriptor_t candidate,
    const cudnnTensorDescriptor_t src_desc,
    cudnnTensorDescriptor_t dest_desc, size_t *dest_size_in_bytes) {
  cudnnTensorTransformDescriptor_t transform = NULL;
  cudnnStatus_t status = validate_transform_descriptor(candidate, &transform);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (!transform->configured || !src_desc || !dest_desc ||
      !dest_size_in_bytes) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  if (transform->nb_dims != 4u) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }
  if (transform_has_folding(transform)) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }

  nvk_cudnn_pooling_tensor_view src_view;
  status = nvk_cudnn_pooling_internal_tensor_view(src_desc, &src_view);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (src_view.rank != 4) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }

  int dimensions[4];
  int strides[4];
  int rank = 0;
  cudnnDataType_t data_type = CUDNN_DATA_FLOAT;
  status = cudnnGetTensorNdDescriptor(src_desc, 4, &data_type, &rank,
                                      dimensions, strides);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (rank != 4) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }
  if (nvk_cudnn_float_storage_bytes(data_type) == 0) {
    status = CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
    goto done;
  }
  for (uint32_t axis = 0; axis < 4u; ++axis) {
    const int64_t padded = (int64_t)dimensions[axis] +
                           transform->pad_before[axis] +
                           transform->pad_after[axis];
    const uint64_t crop = transform_crop_before(transform, axis) +
                          transform_crop_after(transform, axis);
    if (dimensions[axis] <= 0 || crop >= (uint64_t)dimensions[axis] ||
        padded <= 0 || padded > INT_MAX) {
      status = CUDNN_STATUS_BAD_PARAM;
      goto done;
    }
    dimensions[axis] = (int)padded;
  }

  status = cudnnSetTensorNdDescriptorEx(dest_desc, transform->dest_format,
                                        data_type, 4, dimensions);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = cudnnGetTensorSizeInBytes(dest_desc, dest_size_in_bytes);

done:
  nvk_cudnn_error_record(status, "cudnnInitTransformDest", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnTransformTensorEx(
    cudnnHandle_t handle,
    const cudnnTensorTransformDescriptor_t candidate, const void *alpha,
    const cudnnTensorDescriptor_t src_desc, const void *src_data,
    const void *beta, const cudnnTensorDescriptor_t dest_desc,
    void *dest_data) {
  cudnnTensorTransformDescriptor_t transform = NULL;
  cudnnStatus_t status = validate_transform_descriptor(candidate, &transform);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (!transform->configured || !alpha || !beta) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  if (transform->nb_dims != 4u || transform_has_folding(transform)) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }

  status = nvk_cudnn_pooling_internal_validate_handle(handle);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  nvk_cudnn_pooling_tensor_view src_view;
  nvk_cudnn_pooling_tensor_view dest_view;
  status = nvk_cudnn_pooling_internal_tensor_view(src_desc, &src_view);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = nvk_cudnn_pooling_internal_tensor_view(dest_desc, &dest_view);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (src_view.rank != 4 || dest_view.rank != 4) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }
  if ((src_view.format != CUDNN_TENSOR_NCHW &&
       src_view.format != CUDNN_TENSOR_NHWC) ||
      dest_view.format != transform->dest_format) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }

  bool shape_matches_without_padding = true;
  for (uint32_t axis = 0; axis < 4u; ++axis) {
    if (transform_rank4_dimension(&src_view, axis) !=
        transform_rank4_dimension(&dest_view, axis))
      shape_matches_without_padding = false;
  }
  if (!transform_has_padding(transform)) {
    if (!shape_matches_without_padding) {
      status = CUDNN_STATUS_BAD_PARAM;
      goto done;
    }
    status = cudnnTransformTensor(handle, alpha, src_desc, src_data, beta,
                                  dest_desc, dest_data);
    goto done;
  }

  if (src_view.data_type != CUDNN_DATA_FLOAT ||
      dest_view.data_type != CUDNN_DATA_FLOAT) {
    status = CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
    goto done;
  }
  float alpha_value;
  float beta_value;
  memcpy(&alpha_value, alpha, sizeof(alpha_value));
  memcpy(&beta_value, beta, sizeof(beta_value));
  if (alpha_value != 1.0f || beta_value != 0.0f) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }
  if (!src_data || !dest_data) {
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    goto done;
  }

  for (uint32_t axis = 0; axis < 4u; ++axis) {
    const int64_t expected =
                             (int64_t)transform_rank4_dimension(&src_view,
                                                               axis) +
                             transform->pad_before[axis] +
                             transform->pad_after[axis];
    if (expected != transform_rank4_dimension(&dest_view, axis)) {
      status = CUDNN_STATUS_BAD_PARAM;
      goto done;
    }
    const uint64_t crop = transform_crop_before(transform, axis) +
                          transform_crop_after(transform, axis);
    if (crop >=
        (uint64_t)transform_rank4_dimension(&src_view, axis)) {
      status = CUDNN_STATUS_BAD_PARAM;
      goto done;
    }
  }

  size_t src_span = 0;
  size_t dest_span = 0;
  status = nvk_cudnn_pooling_internal_tensor_span(src_desc, false, &src_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = nvk_cudnn_pooling_internal_tensor_span(dest_desc, true, &dest_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (nvk_cudnn_pooling_internal_ranges_overlap(src_data, src_span, dest_data,
                                                 dest_span)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  if (((uintptr_t)src_data % sizeof(float)) != 0 ||
      ((uintptr_t)dest_data % sizeof(float)) != 0) {
    status = CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER;
    goto done;
  }
  status = nvk_cudnn_pooling_internal_validate_device_span(src_data, src_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = nvk_cudnn_pooling_internal_validate_device_span(dest_data,
                                                            dest_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  size_t src_offset_bytes = 0;
  size_t dest_offset_bytes = 0;
  if (!transform_checked_offset_bytes(transform, &src_view, true,
                                      &src_offset_bytes) ||
      !transform_checked_offset_bytes(transform, &dest_view, false,
                                      &dest_offset_bytes) ||
      src_offset_bytes > src_span || dest_offset_bytes > dest_span) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  uintptr_t src_address = (uintptr_t)src_data;
  uintptr_t dest_address = (uintptr_t)dest_data;
  if (src_offset_bytes > UINTPTR_MAX - src_address ||
      dest_offset_bytes > UINTPTR_MAX - dest_address) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }

  int copy_dimensions[4];
  int copy_src_strides[4];
  int copy_strides[4];
  for (uint32_t axis = 0; axis < 4u; ++axis) {
    const int64_t retained =
        (int64_t)transform_rank4_dimension(&src_view, axis) -
        (int64_t)transform_crop_before(transform, axis) -
        (int64_t)transform_crop_after(transform, axis);
    if (retained <= 0 || retained > INT_MAX) {
      status = CUDNN_STATUS_BAD_PARAM;
      goto done;
    }
    copy_dimensions[axis] = (int)retained;
    copy_src_strides[axis] = transform_rank4_stride(&src_view, axis);
    copy_strides[axis] = transform_rank4_stride(&dest_view, axis);
  }
  cudnnTensorDescriptor_t copy_src_desc = NULL;
  cudnnTensorDescriptor_t copy_dest_desc = NULL;
  status = cudnnCreateTensorDescriptor(&copy_src_desc);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = cudnnSetTensorNdDescriptor(copy_src_desc, CUDNN_DATA_FLOAT, 4,
                                      copy_dimensions, copy_src_strides);
  if (status != CUDNN_STATUS_SUCCESS)
    goto cleanup_copy_desc;
  status = cudnnCreateTensorDescriptor(&copy_dest_desc);
  if (status != CUDNN_STATUS_SUCCESS)
    goto cleanup_copy_desc;
  status = cudnnSetTensorNdDescriptor(copy_dest_desc, CUDNN_DATA_FLOAT, 4,
                                      copy_dimensions, copy_strides);
  if (status != CUDNN_STATUS_SUCCESS)
    goto cleanup_copy_desc;

  size_t copy_src_span = 0;
  size_t copy_dest_span = 0;
  status = cudnnGetTensorSizeInBytes(copy_src_desc, &copy_src_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto cleanup_copy_desc;
  status = cudnnGetTensorSizeInBytes(copy_dest_desc, &copy_dest_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto cleanup_copy_desc;
  if (src_offset_bytes > src_span ||
      copy_src_span > src_span - src_offset_bytes ||
      dest_offset_bytes > dest_span ||
      copy_dest_span > dest_span - dest_offset_bytes) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto cleanup_copy_desc;
  }

  {
    const float one = 1.0f;
    const float zero = 0.0f;
    status = cudnnSetTensor(handle, dest_desc, dest_data, &zero);
    if (status == CUDNN_STATUS_SUCCESS) {
      status = cudnnTransformTensor(
          handle, &one, copy_src_desc,
          (const void *)(src_address + src_offset_bytes), &zero, copy_dest_desc,
          (void *)(dest_address + dest_offset_bytes));
    }
  }

cleanup_copy_desc: {
  cudnnStatus_t destroy_status = CUDNN_STATUS_SUCCESS;
  if (copy_dest_desc)
    destroy_status = cudnnDestroyTensorDescriptor(copy_dest_desc);
  cudnnStatus_t destroy_src_status = CUDNN_STATUS_SUCCESS;
  if (copy_src_desc)
    destroy_src_status = cudnnDestroyTensorDescriptor(copy_src_desc);
  if (status == CUDNN_STATUS_SUCCESS)
    status = destroy_status != CUDNN_STATUS_SUCCESS ? destroy_status
                                                    : destroy_src_status;
}

done:
  nvk_cudnn_error_record(status, "cudnnTransformTensorEx", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnTransformFilter(
    cudnnHandle_t handle,
    const cudnnTensorTransformDescriptor_t transform_desc,
    const void *alpha, const cudnnFilterDescriptor_t src_filter_desc,
    const void *src_data, const void *beta,
    const cudnnFilterDescriptor_t dest_filter_desc, void *dest_data) {
  cudnnTensorDescriptor_t src_tensor_desc = NULL;
  cudnnTensorDescriptor_t dest_tensor_desc = NULL;
  cudnnStatus_t status = nvk_cudnn_pooling_internal_validate_handle(handle);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (!transform_desc || !alpha || !src_filter_desc || !src_data || !beta ||
      !dest_filter_desc || !dest_data) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }

  cudnnTensorFormat_t transform_dest_format = CUDNN_TENSOR_NCHW;
  int32_t pad_before[4] = {0};
  int32_t pad_after[4] = {0};
  uint32_t fold[2] = {0};
  cudnnFoldingDirection_t direction = CUDNN_TRANSFORM_FOLD;
  status = cudnnGetTensorTransformDescriptor(
      (cudnnTensorTransformDescriptor_t)transform_desc, 4,
      &transform_dest_format, pad_before, pad_after, fold, &direction);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  for (int axis = 0; axis < 4; ++axis) {
    if (pad_before[axis] != 0 || pad_after[axis] != 0) {
      status = CUDNN_STATUS_NOT_SUPPORTED;
      goto done;
    }
  }
  if (fold[0] > 1u || fold[1] > 1u) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }

  int src_dimensions[8] = {0};
  int dest_dimensions[8] = {0};
  int src_rank = 0;
  int dest_rank = 0;
  cudnnDataType_t src_type = CUDNN_DATA_FLOAT;
  cudnnDataType_t dest_type = CUDNN_DATA_FLOAT;
  cudnnTensorFormat_t src_format = CUDNN_TENSOR_NCHW;
  cudnnTensorFormat_t dest_format = CUDNN_TENSOR_NCHW;
  status = cudnnGetFilterNdDescriptor(src_filter_desc, 8, &src_type,
                                      &src_format, &src_rank, src_dimensions);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = cudnnGetFilterNdDescriptor(dest_filter_desc, 8, &dest_type,
                                      &dest_format, &dest_rank,
                                      dest_dimensions);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (src_rank != 4 || dest_rank != 4) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }
  if (src_type != CUDNN_DATA_FLOAT || dest_type != CUDNN_DATA_FLOAT) {
    status = CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
    goto done;
  }
  if ((src_format != CUDNN_TENSOR_NCHW &&
       src_format != CUDNN_TENSOR_NHWC) ||
      (dest_format != CUDNN_TENSOR_NCHW &&
       dest_format != CUDNN_TENSOR_NHWC)) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }
  if (transform_dest_format != dest_format) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  for (int axis = 0; axis < 4; ++axis) {
    if (src_dimensions[axis] != dest_dimensions[axis]) {
      status = CUDNN_STATUS_BAD_PARAM;
      goto done;
    }
  }

  status = cudnnCreateTensorDescriptor(&src_tensor_desc);
  if (status != CUDNN_STATUS_SUCCESS)
    goto cleanup;
  status = cudnnCreateTensorDescriptor(&dest_tensor_desc);
  if (status != CUDNN_STATUS_SUCCESS)
    goto cleanup;
  status = cudnnSetTensorNdDescriptorEx(
      src_tensor_desc, src_format, CUDNN_DATA_FLOAT, 4, src_dimensions);
  if (status != CUDNN_STATUS_SUCCESS)
    goto cleanup;
  status = cudnnSetTensorNdDescriptorEx(
      dest_tensor_desc, dest_format, CUDNN_DATA_FLOAT, 4, dest_dimensions);
  if (status != CUDNN_STATUS_SUCCESS)
    goto cleanup;

  status = cudnnTransformTensorEx(handle, transform_desc, alpha,
                                  src_tensor_desc, src_data, beta,
                                  dest_tensor_desc, dest_data);

cleanup: {
  cudnnStatus_t destroy_dest_status = CUDNN_STATUS_SUCCESS;
  cudnnStatus_t destroy_src_status = CUDNN_STATUS_SUCCESS;
  if (dest_tensor_desc)
    destroy_dest_status = cudnnDestroyTensorDescriptor(dest_tensor_desc);
  if (src_tensor_desc)
    destroy_src_status = cudnnDestroyTensorDescriptor(src_tensor_desc);
  if (status == CUDNN_STATUS_SUCCESS)
    status = destroy_dest_status != CUDNN_STATUS_SUCCESS
                 ? destroy_dest_status
                 : destroy_src_status;
}

done:
  nvk_cudnn_error_record(status, "cudnnTransformFilter", NULL);
  return status;
}
