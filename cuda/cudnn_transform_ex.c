#define _DARWIN_C_SOURCE 1
#include "cudnn_error_internal.h"
#include "cudnn_api_lock.h"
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

static uint32_t transform_fold_factor(
    const cudnnTensorTransformDescriptor_t descriptor, uint32_t axis) {
  return descriptor->fold[axis] > 1u ? descriptor->fold[axis] : 1u;
}

static int64_t transform_ceil_div_positive(int64_t numerator,
                                           int64_t denominator) {
  return (numerator + denominator - 1) / denominator;
}

static int64_t transform_ceil_div_signed(int64_t numerator,
                                         int64_t denominator) {
  return numerator >= 0
             ? transform_ceil_div_positive(numerator, denominator)
             : numerator / denominator;
}

static bool transform_expected_fold_shape(
    const cudnnTensorTransformDescriptor_t transform,
    const nvk_cudnn_pooling_tensor_view *src, int dimensions[4]) {
  if (!transform || !src || src->rank != 4 ||
      (transform->direction == CUDNN_TRANSFORM_FOLD &&
       (transform->pad_before[0] != 0 || transform->pad_after[0] != 0 ||
        transform->pad_before[1] != 0 || transform->pad_after[1] != 0)) ||
      (transform->direction == CUDNN_TRANSFORM_UNFOLD &&
       (transform->pad_before[0] != 0 || transform->pad_after[0] != 0 ||
        transform->pad_before[1] != 0 || transform->pad_after[1] != 0)))
    return false;

  const int64_t n = transform_rank4_dimension(src, 0);
  const int64_t c = transform_rank4_dimension(src, 1);
  const int64_t h = transform_rank4_dimension(src, 2);
  const int64_t w = transform_rank4_dimension(src, 3);
  const int64_t fold_h = transform_fold_factor(transform, 0);
  const int64_t fold_w = transform_fold_factor(transform, 1);
  if (n <= 0 || c <= 0 || h <= 0 || w <= 0 ||
      fold_h > INT_MAX || fold_w > INT_MAX)
    return false;
  const int64_t phases = fold_h * fold_w;
  int64_t dest_c = 0;
  int64_t dest_h = 0;
  int64_t dest_w = 0;

  if (transform->direction == CUDNN_TRANSFORM_FOLD) {
    const int64_t padded_h = h + transform->pad_before[2] +
                             transform->pad_after[2];
    const int64_t padded_w = w + transform->pad_before[3] +
                             transform->pad_after[3];
    if (padded_h <= 0 || padded_w <= 0 || phases > INT_MAX / c)
      return false;
    dest_c = c * phases;
    dest_h = transform_ceil_div_positive(padded_h, fold_h);
    dest_w = transform_ceil_div_positive(padded_w, fold_w);
  } else if (transform->direction == CUDNN_TRANSFORM_UNFOLD) {
    if (c % phases != 0)
      return false;
    dest_c = c / phases;
    dest_h = h * fold_h + transform->pad_before[2] +
             transform->pad_after[2];
    dest_w = w * fold_w + transform->pad_before[3] +
             transform->pad_after[3];
  } else {
    return false;
  }

  if (dest_c <= 0 || dest_h <= 0 || dest_w <= 0 ||
      dest_c > INT_MAX || dest_h > INT_MAX || dest_w > INT_MAX)
    return false;
  dimensions[0] = (int)n;
  dimensions[1] = (int)dest_c;
  dimensions[2] = (int)dest_h;
  dimensions[3] = (int)dest_w;
  return true;
}

static bool transform_expected_fold_shape_rank5(
    const cudnnTensorTransformDescriptor_t transform,
    const nvk_cudnn_pooling_tensor_view *src, int dimensions[5]) {
  if (!transform || !src || src->rank != 5 ||
      transform->pad_before[0] != 0 || transform->pad_after[0] != 0 ||
      transform->pad_before[1] != 0 || transform->pad_after[1] != 0)
    return false;

  const int64_t n = src->dimensions[0];
  const int64_t c = src->dimensions[1];
  const int64_t d = src->dimensions[2];
  const int64_t h = src->dimensions[3];
  const int64_t w = src->dimensions[4];
  const int64_t fold_d = transform->fold[0] > 1u ? transform->fold[0] : 1u;
  const int64_t fold_h = transform->fold[1] > 1u ? transform->fold[1] : 1u;
  const int64_t fold_w = transform->fold[2] > 1u ? transform->fold[2] : 1u;
  if (fold_d > INT_MAX || fold_h > INT_MAX || fold_w > INT_MAX ||
      fold_d > INT64_MAX / fold_h || fold_d * fold_h > INT64_MAX / fold_w)
    return false;
  const int64_t phases = fold_d * fold_h * fold_w;
  if (n <= 0 || c <= 0 || d <= 0 || h <= 0 || w <= 0 ||
      fold_h > INT_MAX || fold_w > INT_MAX)
    return false;

  int64_t dest_c = 0;
  int64_t dest_d = 0;
  int64_t dest_h = 0;
  int64_t dest_w = 0;
  if (transform->direction == CUDNN_TRANSFORM_FOLD) {
    const int64_t padded_d = d + transform->pad_before[2] +
                             transform->pad_after[2];
    const int64_t padded_h = h + transform->pad_before[3] +
                             transform->pad_after[3];
    const int64_t padded_w = w + transform->pad_before[4] +
                             transform->pad_after[4];
    if (padded_d <= 0 || padded_h <= 0 || padded_w <= 0 ||
        phases > INT_MAX / c)
      return false;
    dest_c = c * phases;
    dest_d = transform_ceil_div_positive(padded_d, fold_d);
    dest_h = transform_ceil_div_positive(padded_h, fold_h);
    dest_w = transform_ceil_div_positive(padded_w, fold_w);
  } else if (transform->direction == CUDNN_TRANSFORM_UNFOLD) {
    if (c % phases != 0)
      return false;
    dest_c = c / phases;
    dest_d = d * fold_d + transform->pad_before[2] +
             transform->pad_after[2];
    dest_h = h * fold_h + transform->pad_before[3] +
             transform->pad_after[3];
    dest_w = w * fold_w + transform->pad_before[4] +
             transform->pad_after[4];
  } else {
    return false;
  }
  if (dest_c <= 0 || dest_d <= 0 || dest_h <= 0 || dest_w <= 0 ||
      dest_c > INT_MAX || dest_d > INT_MAX ||
      dest_h > INT_MAX || dest_w > INT_MAX || n > INT_MAX || d > INT_MAX)
    return false;
  dimensions[0] = (int)n;
  dimensions[1] = (int)dest_c;
  dimensions[2] = (int)dest_d;
  dimensions[3] = (int)dest_h;
  dimensions[4] = (int)dest_w;
  return true;
}

static bool transform_fold_axis_source_range(
    int src_dimension, int32_t pad_before, int32_t pad_after,
    uint32_t fold, uint32_t phase, int *src_start, int *dest_start,
    int *count) {
  int64_t lower = pad_before < 0 ? -(int64_t)pad_before : 0;
  int64_t upper = src_dimension -
                  (pad_after < 0 ? -(int64_t)pad_after : 0);
  if (lower < 0)
    lower = 0;
  if (upper > src_dimension)
    upper = src_dimension;
  if (lower >= upper) {
    *count = 0;
    return true;
  }

  int64_t phase_delta =
      ((int64_t)phase - ((lower + pad_before) % fold) + fold) % fold;
  int64_t first = lower + phase_delta;
  if (first >= upper) {
    *count = 0;
    return true;
  }
  const int64_t folded = (first + pad_before) / fold;
  const int64_t length = (upper - first - 1) / fold + 1;
  if (folded < 0 || folded > INT_MAX || first > INT_MAX ||
      length <= 0 || length > INT_MAX)
    return false;
  *src_start = (int)first;
  *dest_start = (int)folded;
  *count = (int)length;
  return true;
}

static bool transform_unfold_axis_source_range(
    int src_dimension, int dest_dimension, int32_t pad_before, uint32_t fold,
    uint32_t phase, int *src_start, int *dest_start, int *count) {
  int64_t first = transform_ceil_div_signed(
      -(int64_t)pad_before - phase, fold);
  int64_t end = transform_ceil_div_signed(
      (int64_t)dest_dimension - pad_before - phase, fold);
  if (first < 0)
    first = 0;
  if (end > src_dimension)
    end = src_dimension;
  if (end < 0)
    end = 0;
  if (first > src_dimension)
    first = src_dimension;
  if (first >= end) {
    *count = 0;
    return true;
  }
  const int64_t destination = first * fold + phase + pad_before;
  const int64_t length = end - first;
  if (destination < 0 || destination > INT_MAX || length > INT_MAX)
    return false;
  *src_start = (int)first;
  *dest_start = (int)destination;
  *count = (int)length;
  return true;
}

static bool transform_element_offset_bytes(uint64_t elements,
                                           size_t element_bytes,
                                           size_t *bytes) {
  if (!bytes || element_bytes == 0 || elements > SIZE_MAX / element_bytes)
    return false;
  *bytes = (size_t)elements * element_bytes;
  return true;
}

static cudnnStatus_t transform_tensor_fold_unfold(
    cudnnHandle_t handle,
    const cudnnTensorTransformDescriptor_t transform,
    const void *alpha, const cudnnTensorDescriptor_t src_desc,
    const void *src_data, const void *beta,
    const cudnnTensorDescriptor_t dest_desc, void *dest_data,
    const nvk_cudnn_pooling_tensor_view *src_view,
    const nvk_cudnn_pooling_tensor_view *dest_view) {
  if (src_view->data_type != CUDNN_DATA_FLOAT ||
      dest_view->data_type != CUDNN_DATA_FLOAT)
    return CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
  if (!src_data || !dest_data)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  if (((uintptr_t)src_data % sizeof(float)) != 0 ||
      ((uintptr_t)dest_data % sizeof(float)) != 0)
    return CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER;

  int expected_dims[4];
  if (!transform_expected_fold_shape(transform, src_view, expected_dims))
    return CUDNN_STATUS_BAD_PARAM;
  for (uint32_t axis = 0; axis < 4u; ++axis) {
    if (transform_rank4_dimension(dest_view, axis) != expected_dims[axis])
      return CUDNN_STATUS_BAD_PARAM;
  }

  float alpha_value = 0.0f;
  float beta_value = 0.0f;
  memcpy(&alpha_value, alpha, sizeof(alpha_value));
  memcpy(&beta_value, beta, sizeof(beta_value));
  if (transform->direction == CUDNN_TRANSFORM_FOLD &&
      (alpha_value != 1.0f || beta_value != 0.0f))
    return CUDNN_STATUS_NOT_SUPPORTED;

  size_t src_span = 0;
  size_t dest_span = 0;
  cudnnStatus_t status = nvk_cudnn_pooling_internal_tensor_span(
      src_desc, false, &src_span);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = nvk_cudnn_pooling_internal_tensor_span(dest_desc, true,
                                                   &dest_span);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (nvk_cudnn_pooling_internal_ranges_overlap(src_data, src_span,
                                                 dest_data, dest_span))
    return CUDNN_STATUS_BAD_PARAM;
  status = nvk_cudnn_pooling_internal_validate_device_span(src_data, src_span);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = nvk_cudnn_pooling_internal_validate_device_span(dest_data,
                                                            dest_span);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;

  const float zero = 0.0f;
  if (transform->direction == CUDNN_TRANSFORM_FOLD) {
    status = cudnnSetTensor(handle, dest_desc, dest_data, &zero);
  } else if (beta_value == 0.0f) {
    status = cudnnSetTensor(handle, dest_desc, dest_data, &zero);
  } else {
    status = cudnnScaleTensor(handle, dest_desc, dest_data, &beta_value);
  }
  if (status != CUDNN_STATUS_SUCCESS)
    return status;

  cudnnTensorDescriptor_t src_subview = NULL;
  cudnnTensorDescriptor_t dest_subview = NULL;
  status = cudnnCreateTensorDescriptor(&src_subview);
  if (status != CUDNN_STATUS_SUCCESS)
    goto cleanup;
  status = cudnnCreateTensorDescriptor(&dest_subview);
  if (status != CUDNN_STATUS_SUCCESS)
    goto cleanup;

  const uint32_t fold_h = transform_fold_factor(transform, 0);
  const uint32_t fold_w = transform_fold_factor(transform, 1);
  const uint64_t phase_count = (uint64_t)fold_h * fold_w;
  const int src_n = transform_rank4_dimension(src_view, 0);
  const int src_c = transform_rank4_dimension(src_view, 1);
  const int dest_c = transform_rank4_dimension(dest_view, 1);
  const int src_h = transform_rank4_dimension(src_view, 2);
  const int src_w = transform_rank4_dimension(src_view, 3);
  const int dest_h = transform_rank4_dimension(dest_view, 2);
  const int dest_w = transform_rank4_dimension(dest_view, 3);
  const int src_n_stride = transform_rank4_stride(src_view, 0);
  const int src_c_stride = transform_rank4_stride(src_view, 1);
  const int src_h_stride = transform_rank4_stride(src_view, 2);
  const int src_w_stride = transform_rank4_stride(src_view, 3);
  const int dest_n_stride = transform_rank4_stride(dest_view, 0);
  const int dest_c_stride = transform_rank4_stride(dest_view, 1);
  const int dest_h_stride = transform_rank4_stride(dest_view, 2);
  const int dest_w_stride = transform_rank4_stride(dest_view, 3);
  const float one = 1.0f;

  for (uint32_t phase_h = 0; phase_h < fold_h; ++phase_h) {
    for (uint32_t phase_w = 0; phase_w < fold_w; ++phase_w) {
      const uint64_t phase = (uint64_t)phase_h * fold_w + phase_w;
      int src_start_h = 0, dest_start_h = 0, count_h = 0;
      int src_start_w = 0, dest_start_w = 0, count_w = 0;
      bool range_ok = false;
      if (transform->direction == CUDNN_TRANSFORM_FOLD) {
        range_ok = transform_fold_axis_source_range(
                       src_h, transform->pad_before[2],
                       transform->pad_after[2], fold_h, phase_h,
                       &src_start_h, &dest_start_h, &count_h) &&
                   transform_fold_axis_source_range(
                       src_w, transform->pad_before[3],
                       transform->pad_after[3], fold_w, phase_w,
                       &src_start_w, &dest_start_w, &count_w);
      } else {
        range_ok = transform_unfold_axis_source_range(
                       src_h, dest_h, transform->pad_before[2], fold_h,
                       phase_h, &src_start_h, &dest_start_h, &count_h) &&
                   transform_unfold_axis_source_range(
                       src_w, dest_w, transform->pad_before[3], fold_w,
                       phase_w, &src_start_w, &dest_start_w, &count_w);
      }
      if (!range_ok) {
        status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
        goto cleanup;
      }
      if (count_h == 0 || count_w == 0)
        continue;

      int dims[4] = {src_n, transform->direction == CUDNN_TRANSFORM_FOLD
                                ? src_c
                                : dest_c,
                     count_h, count_w};
      int src_strides[4] = {src_n_stride, 0, 0, 0};
      int dest_strides[4] = {dest_n_stride, 0, 0, 0};
      uint64_t src_offset_elements = 0;
      uint64_t dest_offset_elements = 0;
      if (transform->direction == CUDNN_TRANSFORM_FOLD) {
        const int64_t src_view_c_stride = src_c_stride;
        const int64_t dest_view_c_stride =
            (int64_t)dest_c_stride * (int64_t)phase_count;
        const int64_t src_view_h_stride = (int64_t)src_h_stride * fold_h;
        const int64_t src_view_w_stride = (int64_t)src_w_stride * fold_w;
        if (dest_view_c_stride > INT_MAX || src_view_h_stride > INT_MAX ||
            src_view_w_stride > INT_MAX) {
          status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
          goto cleanup;
        }
        src_strides[1] = (int)src_view_c_stride;
        src_strides[2] = (int)src_view_h_stride;
        src_strides[3] = (int)src_view_w_stride;
        dest_strides[1] = (int)dest_view_c_stride;
        dest_strides[2] = dest_h_stride;
        dest_strides[3] = dest_w_stride;
        src_offset_elements = (uint64_t)src_start_h * src_h_stride +
                              (uint64_t)src_start_w * src_w_stride;
        dest_offset_elements = phase * (uint64_t)dest_c_stride +
                               (uint64_t)dest_start_h * dest_h_stride +
                               (uint64_t)dest_start_w * dest_w_stride;
      } else {
        const int64_t src_view_c_stride =
            (int64_t)src_c_stride * (int64_t)phase_count;
        const int64_t dest_view_h_stride = (int64_t)dest_h_stride * fold_h;
        const int64_t dest_view_w_stride = (int64_t)dest_w_stride * fold_w;
        if (src_view_c_stride > INT_MAX || dest_view_h_stride > INT_MAX ||
            dest_view_w_stride > INT_MAX) {
          status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
          goto cleanup;
        }
        src_strides[1] = (int)src_view_c_stride;
        src_strides[2] = src_h_stride;
        src_strides[3] = src_w_stride;
        dest_strides[1] = dest_c_stride;
        dest_strides[2] = (int)dest_view_h_stride;
        dest_strides[3] = (int)dest_view_w_stride;
        src_offset_elements = phase * (uint64_t)src_c_stride +
                              (uint64_t)src_start_h * src_h_stride +
                              (uint64_t)src_start_w * src_w_stride;
        dest_offset_elements =
            (uint64_t)dest_start_h * dest_h_stride +
            (uint64_t)dest_start_w * dest_w_stride;
      }

      size_t src_offset_bytes = 0;
      size_t dest_offset_bytes = 0;
      if (!transform_element_offset_bytes(src_offset_elements,
                                          nvk_cudnn_float_storage_bytes(
                                              src_view->data_type),
                                          &src_offset_bytes) ||
          !transform_element_offset_bytes(dest_offset_elements,
                                          nvk_cudnn_float_storage_bytes(
                                              dest_view->data_type),
                                          &dest_offset_bytes) ||
          src_offset_bytes > src_span || dest_offset_bytes > dest_span) {
        status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
        goto cleanup;
      }
      uintptr_t src_address = (uintptr_t)src_data;
      uintptr_t dest_address = (uintptr_t)dest_data;
      if (src_offset_bytes > UINTPTR_MAX - src_address ||
          dest_offset_bytes > UINTPTR_MAX - dest_address) {
        status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
        goto cleanup;
      }

      status = cudnnSetTensorNdDescriptor(src_subview, CUDNN_DATA_FLOAT, 4,
                                           dims, src_strides);
      if (status != CUDNN_STATUS_SUCCESS)
        goto cleanup;
      status = cudnnSetTensorNdDescriptor(dest_subview, CUDNN_DATA_FLOAT, 4,
                                           dims, dest_strides);
      if (status != CUDNN_STATUS_SUCCESS)
        goto cleanup;
      size_t src_subview_span = 0;
      size_t dest_subview_span = 0;
      status = cudnnGetTensorSizeInBytes(src_subview, &src_subview_span);
      if (status != CUDNN_STATUS_SUCCESS)
        goto cleanup;
      status = cudnnGetTensorSizeInBytes(dest_subview, &dest_subview_span);
      if (status != CUDNN_STATUS_SUCCESS)
        goto cleanup;
      if (src_subview_span > src_span - src_offset_bytes ||
          dest_subview_span > dest_span - dest_offset_bytes) {
        status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
        goto cleanup;
      }

      status = cudnnTransformTensor(
          handle,
          transform->direction == CUDNN_TRANSFORM_FOLD ? &one : &alpha_value,
          src_subview, (const void *)(src_address + src_offset_bytes),
          transform->direction == CUDNN_TRANSFORM_FOLD ? &zero : &one,
          dest_subview, (void *)(dest_address + dest_offset_bytes));
      if (status != CUDNN_STATUS_SUCCESS)
        goto cleanup;
    }
  }

cleanup: {
  cudnnStatus_t destroy_dest_status = CUDNN_STATUS_SUCCESS;
  cudnnStatus_t destroy_src_status = CUDNN_STATUS_SUCCESS;
  if (dest_subview)
    destroy_dest_status = cudnnDestroyTensorDescriptor(dest_subview);
  if (src_subview)
    destroy_src_status = cudnnDestroyTensorDescriptor(src_subview);
  if (status == CUDNN_STATUS_SUCCESS)
    status = destroy_dest_status != CUDNN_STATUS_SUCCESS
                 ? destroy_dest_status
                 : destroy_src_status;
}
  return status;
}

static cudnnStatus_t transform_tensor_fold_unfold_rank5(
    cudnnHandle_t handle,
    const cudnnTensorTransformDescriptor_t transform,
    const void *alpha, const cudnnTensorDescriptor_t src_desc,
    const void *src_data, const void *beta,
    const cudnnTensorDescriptor_t dest_desc, void *dest_data,
    const nvk_cudnn_pooling_tensor_view *src_view,
    const nvk_cudnn_pooling_tensor_view *dest_view) {
  if (src_view->data_type != dest_view->data_type ||
      nvk_cudnn_float_storage_bytes(src_view->data_type) == 0)
    return CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
  if (!src_data || !dest_data)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  const size_t storage_bytes =
      nvk_cudnn_float_storage_bytes(src_view->data_type);
  if (((uintptr_t)src_data % storage_bytes) != 0 ||
      ((uintptr_t)dest_data % storage_bytes) != 0)
    return CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER;

  int expected_dims[5] = {0};
  if (!transform_expected_fold_shape_rank5(transform, src_view,
                                           expected_dims))
    return CUDNN_STATUS_BAD_PARAM;
  for (uint32_t axis = 0; axis < 5u; ++axis) {
    if (dest_view->dimensions[axis] != expected_dims[axis])
      return CUDNN_STATUS_BAD_PARAM;
  }

  float alpha_value = 0.0f;
  float beta_value = 0.0f;
  memcpy(&alpha_value, alpha, sizeof(alpha_value));
  memcpy(&beta_value, beta, sizeof(beta_value));
  if (transform->direction == CUDNN_TRANSFORM_FOLD &&
      (alpha_value != 1.0f || beta_value != 0.0f))
    return CUDNN_STATUS_NOT_SUPPORTED;

  size_t src_span = 0;
  size_t dest_span = 0;
  cudnnStatus_t status = nvk_cudnn_pooling_internal_tensor_span(
      src_desc, false, &src_span);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = nvk_cudnn_pooling_internal_tensor_span(dest_desc, true,
                                                   &dest_span);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (nvk_cudnn_pooling_internal_ranges_overlap(src_data, src_span,
                                                 dest_data, dest_span))
    return CUDNN_STATUS_BAD_PARAM;
  status = nvk_cudnn_pooling_internal_validate_device_span(src_data, src_span);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = nvk_cudnn_pooling_internal_validate_device_span(dest_data,
                                                            dest_span);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;

  const float zero = 0.0f;
  if (transform->direction == CUDNN_TRANSFORM_FOLD) {
    if (src_view->data_type == CUDNN_DATA_FLOAT)
      status = cudnnSetTensor(handle, dest_desc, dest_data, &zero);
    else
      status = cudnnAddTensor(handle, &zero, dest_desc, dest_data, &zero,
                              dest_desc, dest_data);
  } else if (beta_value == 0.0f) {
    if (src_view->data_type == CUDNN_DATA_FLOAT)
      status = cudnnSetTensor(handle, dest_desc, dest_data, &zero);
    else
      status = cudnnAddTensor(handle, &zero, dest_desc, dest_data, &zero,
                              dest_desc, dest_data);
  } else {
    status = cudnnScaleTensor(handle, dest_desc, dest_data, &beta_value);
  }
  if (status != CUDNN_STATUS_SUCCESS)
    return status;

  cudnnTensorDescriptor_t src_subview = NULL;
  cudnnTensorDescriptor_t dest_subview = NULL;
  status = cudnnCreateTensorDescriptor(&src_subview);
  if (status != CUDNN_STATUS_SUCCESS)
    goto cleanup;
  status = cudnnCreateTensorDescriptor(&dest_subview);
  if (status != CUDNN_STATUS_SUCCESS)
    goto cleanup;

  const uint32_t fold_d = transform->fold[0] > 1u ? transform->fold[0] : 1u;
  const uint32_t fold_h = transform->fold[1] > 1u ? transform->fold[1] : 1u;
  const uint32_t fold_w = transform->fold[2] > 1u ? transform->fold[2] : 1u;
  const uint64_t phase_count = (uint64_t)fold_d * fold_h * fold_w;
  const int src_n = src_view->dimensions[0];
  const int src_c = src_view->dimensions[1];
  const int src_d = src_view->dimensions[2];
  const int dest_c = dest_view->dimensions[1];
  const int dest_d = dest_view->dimensions[2];
  const int src_h = src_view->dimensions[3];
  const int src_w = src_view->dimensions[4];
  const int dest_h = dest_view->dimensions[3];
  const int dest_w = dest_view->dimensions[4];
  const int src_n_stride = src_view->strides[0];
  const int src_c_stride = src_view->strides[1];
  const int src_d_stride = src_view->strides[2];
  const int src_h_stride = src_view->strides[3];
  const int src_w_stride = src_view->strides[4];
  const int dest_n_stride = dest_view->strides[0];
  const int dest_c_stride = dest_view->strides[1];
  const int dest_d_stride = dest_view->strides[2];
  const int dest_h_stride = dest_view->strides[3];
  const int dest_w_stride = dest_view->strides[4];
  const float one = 1.0f;

  for (uint32_t phase_d = 0; phase_d < fold_d; ++phase_d) {
    for (uint32_t phase_h = 0; phase_h < fold_h; ++phase_h) {
      for (uint32_t phase_w = 0; phase_w < fold_w; ++phase_w) {
      const uint64_t phase =
          ((uint64_t)phase_d * fold_h + phase_h) * fold_w + phase_w;
      int src_start_d = 0, dest_start_d = 0, count_d = 0;
      int src_start_h = 0, dest_start_h = 0, count_h = 0;
      int src_start_w = 0, dest_start_w = 0, count_w = 0;
      bool range_ok = false;
      if (transform->direction == CUDNN_TRANSFORM_FOLD) {
        range_ok = transform_fold_axis_source_range(
                       src_d, transform->pad_before[2],
                       transform->pad_after[2], fold_d, phase_d,
                       &src_start_d, &dest_start_d, &count_d) &&
                   transform_fold_axis_source_range(
                       src_h, transform->pad_before[3],
                       transform->pad_after[3], fold_h, phase_h,
                       &src_start_h, &dest_start_h, &count_h) &&
                   transform_fold_axis_source_range(
                       src_w, transform->pad_before[4],
                       transform->pad_after[4], fold_w, phase_w,
                       &src_start_w, &dest_start_w, &count_w);
      } else {
        range_ok = transform_unfold_axis_source_range(
                       src_d, dest_d, transform->pad_before[2], fold_d,
                       phase_d, &src_start_d, &dest_start_d, &count_d) &&
                   transform_unfold_axis_source_range(
                       src_h, dest_h, transform->pad_before[3], fold_h,
                       phase_h, &src_start_h, &dest_start_h, &count_h) &&
                   transform_unfold_axis_source_range(
                       src_w, dest_w, transform->pad_before[4], fold_w,
                       phase_w, &src_start_w, &dest_start_w, &count_w);
      }
      if (!range_ok) {
        status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
        goto cleanup;
      }
      if (count_d == 0 || count_h == 0 || count_w == 0)
        continue;

      int dims[5] = {src_n, transform->direction == CUDNN_TRANSFORM_FOLD
                                ? src_c
                                : dest_c,
                     count_d, count_h, count_w};
      int src_strides[5] = {src_n_stride, 0, 0, 0, 0};
      int dest_strides[5] = {dest_n_stride, 0, 0, 0, 0};
      uint64_t src_offset_elements = 0;
      uint64_t dest_offset_elements = 0;
      if (transform->direction == CUDNN_TRANSFORM_FOLD) {
        const int64_t dest_view_c_stride =
            (int64_t)dest_c_stride * (int64_t)phase_count;
        const int64_t src_view_d_stride = (int64_t)src_d_stride * fold_d;
        const int64_t src_view_h_stride = (int64_t)src_h_stride * fold_h;
        const int64_t src_view_w_stride = (int64_t)src_w_stride * fold_w;
        if (dest_view_c_stride > INT_MAX || src_view_d_stride > INT_MAX ||
            src_view_h_stride > INT_MAX ||
            src_view_w_stride > INT_MAX) {
          status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
          goto cleanup;
        }
        src_strides[1] = src_c_stride;
        src_strides[2] = (int)src_view_d_stride;
        src_strides[3] = (int)src_view_h_stride;
        src_strides[4] = (int)src_view_w_stride;
        dest_strides[1] = (int)dest_view_c_stride;
        dest_strides[2] = dest_d_stride;
        dest_strides[3] = dest_h_stride;
        dest_strides[4] = dest_w_stride;
        src_offset_elements = (uint64_t)src_start_d * src_d_stride +
                              (uint64_t)src_start_h * src_h_stride +
                              (uint64_t)src_start_w * src_w_stride;
        dest_offset_elements = phase * (uint64_t)dest_c_stride +
                               (uint64_t)dest_start_d * dest_d_stride +
                               (uint64_t)dest_start_h * dest_h_stride +
                               (uint64_t)dest_start_w * dest_w_stride;
      } else {
        const int64_t src_view_c_stride =
            (int64_t)src_c_stride * (int64_t)phase_count;
        const int64_t dest_view_d_stride = (int64_t)dest_d_stride * fold_d;
        const int64_t dest_view_h_stride = (int64_t)dest_h_stride * fold_h;
        const int64_t dest_view_w_stride = (int64_t)dest_w_stride * fold_w;
        if (src_view_c_stride > INT_MAX || dest_view_d_stride > INT_MAX ||
            dest_view_h_stride > INT_MAX ||
            dest_view_w_stride > INT_MAX) {
          status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
          goto cleanup;
        }
        src_strides[1] = (int)src_view_c_stride;
        src_strides[2] = src_d_stride;
        src_strides[3] = src_h_stride;
        src_strides[4] = src_w_stride;
        dest_strides[1] = dest_c_stride;
        dest_strides[2] = (int)dest_view_d_stride;
        dest_strides[3] = (int)dest_view_h_stride;
        dest_strides[4] = (int)dest_view_w_stride;
        src_offset_elements = phase * (uint64_t)src_c_stride +
                              (uint64_t)src_start_d * src_d_stride +
                              (uint64_t)src_start_h * src_h_stride +
                              (uint64_t)src_start_w * src_w_stride;
        dest_offset_elements = (uint64_t)dest_start_d * dest_d_stride +
                               (uint64_t)dest_start_h * dest_h_stride +
                               (uint64_t)dest_start_w * dest_w_stride;
      }

      size_t src_offset_bytes = 0;
      size_t dest_offset_bytes = 0;
      if (!transform_element_offset_bytes(src_offset_elements,
                                          nvk_cudnn_float_storage_bytes(
                                              src_view->data_type),
                                          &src_offset_bytes) ||
          !transform_element_offset_bytes(dest_offset_elements,
                                          nvk_cudnn_float_storage_bytes(
                                              dest_view->data_type),
                                          &dest_offset_bytes) ||
          src_offset_bytes > src_span || dest_offset_bytes > dest_span) {
        status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
        goto cleanup;
      }
      const uintptr_t src_address = (uintptr_t)src_data;
      const uintptr_t dest_address = (uintptr_t)dest_data;
      if (src_offset_bytes > UINTPTR_MAX - src_address ||
          dest_offset_bytes > UINTPTR_MAX - dest_address) {
        status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
        goto cleanup;
      }

      status = cudnnSetTensorNdDescriptor(src_subview, src_view->data_type, 5,
                                           dims, src_strides);
      if (status != CUDNN_STATUS_SUCCESS)
        goto cleanup;
      status = cudnnSetTensorNdDescriptor(dest_subview, dest_view->data_type, 5,
                                           dims, dest_strides);
      if (status != CUDNN_STATUS_SUCCESS)
        goto cleanup;
      size_t src_subview_span = 0;
      size_t dest_subview_span = 0;
      status = cudnnGetTensorSizeInBytes(src_subview, &src_subview_span);
      if (status != CUDNN_STATUS_SUCCESS)
        goto cleanup;
      status = cudnnGetTensorSizeInBytes(dest_subview, &dest_subview_span);
      if (status != CUDNN_STATUS_SUCCESS)
        goto cleanup;
      if (src_subview_span > src_span - src_offset_bytes ||
          dest_subview_span > dest_span - dest_offset_bytes) {
        status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
        goto cleanup;
      }

      status = cudnnTransformTensor(
          handle,
          transform->direction == CUDNN_TRANSFORM_FOLD ? &one : &alpha_value,
          src_subview, (const void *)(src_address + src_offset_bytes),
          transform->direction == CUDNN_TRANSFORM_FOLD ? &zero : &one,
          dest_subview, (void *)(dest_address + dest_offset_bytes));
      if (status != CUDNN_STATUS_SUCCESS)
        goto cleanup;
      }
    }
  }

cleanup: {
  cudnnStatus_t destroy_dest_status = CUDNN_STATUS_SUCCESS;
  cudnnStatus_t destroy_src_status = CUDNN_STATUS_SUCCESS;
  if (dest_subview)
    destroy_dest_status = cudnnDestroyTensorDescriptor(dest_subview);
  if (src_subview)
    destroy_src_status = cudnnDestroyTensorDescriptor(src_subview);
  if (status == CUDNN_STATUS_SUCCESS)
    status = destroy_dest_status != CUDNN_STATUS_SUCCESS
                 ? destroy_dest_status
                 : destroy_src_status;
}
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnCreateTensorTransformDescriptor(
    cudnnTensorTransformDescriptor_t *out) {
  NVK_CUDNN_API_GUARD();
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
  NVK_CUDNN_API_GUARD();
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
  NVK_CUDNN_API_GUARD();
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
  NVK_CUDNN_API_GUARD();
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
  NVK_CUDNN_API_GUARD();
  cudnnTensorTransformDescriptor_t transform = NULL;
  cudnnStatus_t status = validate_transform_descriptor(candidate, &transform);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (!transform->configured || !src_desc || !dest_desc ||
      !dest_size_in_bytes) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  if (transform->nb_dims != 4u && transform->nb_dims != 5u) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }

  nvk_cudnn_pooling_tensor_view src_view;
  status = nvk_cudnn_pooling_internal_tensor_view(src_desc, &src_view);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (src_view.rank != (int)transform->nb_dims) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }

  int dimensions[NVK_CUDNN_TRANSFORM_MAX_DIMS] = {0};
  int strides[NVK_CUDNN_TRANSFORM_MAX_DIMS] = {0};
  int rank = 0;
  cudnnDataType_t data_type = CUDNN_DATA_FLOAT;
  status = cudnnGetTensorNdDescriptor(src_desc,
                                      NVK_CUDNN_TRANSFORM_MAX_DIMS, &data_type, &rank,
                                      dimensions, strides);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (rank != (int)transform->nb_dims) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }
  if (nvk_cudnn_float_storage_bytes(data_type) == 0) {
    status = CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
    goto done;
  }
  if (transform_has_folding(transform)) {
    if (transform->nb_dims == 4u) {
      int folded_dimensions[4];
      if (!transform_expected_fold_shape(transform, &src_view,
                                         folded_dimensions)) {
        status = CUDNN_STATUS_BAD_PARAM;
        goto done;
      }
      memcpy(dimensions, folded_dimensions, sizeof(folded_dimensions));
    } else {
      int folded_dimensions[5];
      if (!transform_expected_fold_shape_rank5(transform, &src_view,
                                               folded_dimensions)) {
        status = CUDNN_STATUS_BAD_PARAM;
        goto done;
      }
      memcpy(dimensions, folded_dimensions, sizeof(folded_dimensions));
    }
  } else {
    for (uint32_t axis = 0; axis < transform->nb_dims; ++axis) {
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
  }

  status = cudnnSetTensorNdDescriptorEx(dest_desc, transform->dest_format,
                                        data_type, rank, dimensions);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = cudnnGetTensorSizeInBytes(dest_desc, dest_size_in_bytes);

done:
  nvk_cudnn_error_record(status, "cudnnInitTransformDest", NULL);
  return status;
}

static bool transform_rank5_checked_offset_bytes(
    const cudnnTensorTransformDescriptor_t descriptor,
    const nvk_cudnn_pooling_tensor_view *tensor, bool source,
    size_t *offset_bytes) {
  uint64_t offset_elements = 0;
  for (uint32_t axis = 0; axis < 5u; ++axis) {
    const uint64_t start = source
                               ? transform_crop_before(descriptor, axis)
                               : transform_positive_pad_before(descriptor,
                                                               axis);
    const uint64_t stride = (uint32_t)tensor->strides[axis];
    if (stride != 0 && start > (UINT64_MAX - offset_elements) / stride)
      return false;
    offset_elements += start * stride;
  }
  if (offset_elements > SIZE_MAX / sizeof(float))
    return false;
  *offset_bytes = (size_t)offset_elements * sizeof(float);
  return true;
}

static cudnnStatus_t transform_tensor_padding_rank5(
    cudnnHandle_t handle,
    const cudnnTensorTransformDescriptor_t transform, const void *alpha,
    const cudnnTensorDescriptor_t src_desc, const void *src_data,
    const void *beta, const cudnnTensorDescriptor_t dest_desc,
    void *dest_data, const nvk_cudnn_pooling_tensor_view *src_view,
    const nvk_cudnn_pooling_tensor_view *dest_view) {
  if (src_view->data_type != CUDNN_DATA_FLOAT ||
      dest_view->data_type != CUDNN_DATA_FLOAT)
    return CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
  if (!src_data || !dest_data)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;

  float alpha_value = 0.0f;
  float beta_value = 0.0f;
  memcpy(&alpha_value, alpha, sizeof(alpha_value));
  memcpy(&beta_value, beta, sizeof(beta_value));
  if (alpha_value != 1.0f || beta_value != 0.0f)
    return CUDNN_STATUS_NOT_SUPPORTED;

  for (uint32_t axis = 0; axis < 5u; ++axis) {
    const int64_t expected = (int64_t)src_view->dimensions[axis] +
                             transform->pad_before[axis] +
                             transform->pad_after[axis];
    if (expected != dest_view->dimensions[axis])
      return CUDNN_STATUS_BAD_PARAM;
    const uint64_t crop = transform_crop_before(transform, axis) +
                          transform_crop_after(transform, axis);
    if (crop >= (uint64_t)src_view->dimensions[axis])
      return CUDNN_STATUS_BAD_PARAM;
  }

  size_t src_span = 0;
  size_t dest_span = 0;
  cudnnStatus_t status = nvk_cudnn_pooling_internal_tensor_span(
      src_desc, false, &src_span);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = nvk_cudnn_pooling_internal_tensor_span(dest_desc, true,
                                                   &dest_span);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (nvk_cudnn_pooling_internal_ranges_overlap(src_data, src_span, dest_data,
                                                 dest_span))
    return CUDNN_STATUS_BAD_PARAM;
  if (((uintptr_t)src_data % sizeof(float)) != 0 ||
      ((uintptr_t)dest_data % sizeof(float)) != 0)
    return CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER;
  status = nvk_cudnn_pooling_internal_validate_device_span(src_data, src_span);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = nvk_cudnn_pooling_internal_validate_device_span(dest_data,
                                                            dest_span);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;

  size_t src_offset_bytes = 0;
  size_t dest_offset_bytes = 0;
  if (!transform_rank5_checked_offset_bytes(transform, src_view, true,
                                            &src_offset_bytes) ||
      !transform_rank5_checked_offset_bytes(transform, dest_view, false,
                                            &dest_offset_bytes) ||
      src_offset_bytes > src_span || dest_offset_bytes > dest_span)
    return CUDNN_STATUS_BAD_PARAM;
  const uintptr_t src_address = (uintptr_t)src_data;
  const uintptr_t dest_address = (uintptr_t)dest_data;
  if (src_offset_bytes > UINTPTR_MAX - src_address ||
      dest_offset_bytes > UINTPTR_MAX - dest_address)
    return CUDNN_STATUS_BAD_PARAM;

  int copy_dimensions[5] = {0};
  int copy_src_strides[5] = {0};
  int copy_strides[5] = {0};
  for (uint32_t axis = 0; axis < 5u; ++axis) {
    const int64_t retained = (int64_t)src_view->dimensions[axis] -
                             (int64_t)transform_crop_before(transform, axis) -
                             (int64_t)transform_crop_after(transform, axis);
    if (retained <= 0 || retained > INT_MAX)
      return CUDNN_STATUS_BAD_PARAM;
    copy_dimensions[axis] = (int)retained;
    copy_src_strides[axis] = src_view->strides[axis];
    copy_strides[axis] = dest_view->strides[axis];
  }

  cudnnTensorDescriptor_t copy_src_desc = NULL;
  cudnnTensorDescriptor_t copy_dest_desc = NULL;
  status = cudnnCreateTensorDescriptor(&copy_src_desc);
  if (status != CUDNN_STATUS_SUCCESS)
    goto cleanup;
  status = cudnnSetTensorNdDescriptor(copy_src_desc, CUDNN_DATA_FLOAT, 5,
                                      copy_dimensions, copy_src_strides);
  if (status != CUDNN_STATUS_SUCCESS)
    goto cleanup;
  status = cudnnCreateTensorDescriptor(&copy_dest_desc);
  if (status != CUDNN_STATUS_SUCCESS)
    goto cleanup;
  status = cudnnSetTensorNdDescriptor(copy_dest_desc, CUDNN_DATA_FLOAT, 5,
                                      copy_dimensions, copy_strides);
  if (status != CUDNN_STATUS_SUCCESS)
    goto cleanup;

  size_t copy_src_span = 0;
  size_t copy_dest_span = 0;
  status = cudnnGetTensorSizeInBytes(copy_src_desc, &copy_src_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto cleanup;
  status = cudnnGetTensorSizeInBytes(copy_dest_desc, &copy_dest_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto cleanup;
  if (copy_src_span > src_span - src_offset_bytes ||
      copy_dest_span > dest_span - dest_offset_bytes) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto cleanup;
  }

  {
    const float one = 1.0f;
    const float zero = 0.0f;
    status = cudnnSetTensor(handle, dest_desc, dest_data, &zero);
    if (status == CUDNN_STATUS_SUCCESS)
      status = cudnnTransformTensor(
          handle, &one, copy_src_desc,
          (const void *)(src_address + src_offset_bytes), &zero,
          copy_dest_desc, (void *)(dest_address + dest_offset_bytes));
  }

cleanup:
  if (copy_dest_desc) {
    cudnnStatus_t destroy_status = cudnnDestroyTensorDescriptor(copy_dest_desc);
    if (status == CUDNN_STATUS_SUCCESS)
      status = destroy_status;
  }
  if (copy_src_desc) {
    cudnnStatus_t destroy_status = cudnnDestroyTensorDescriptor(copy_src_desc);
    if (status == CUDNN_STATUS_SUCCESS)
      status = destroy_status;
  }
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnTransformTensorEx(
    cudnnHandle_t handle,
    const cudnnTensorTransformDescriptor_t candidate, const void *alpha,
    const cudnnTensorDescriptor_t src_desc, const void *src_data,
    const void *beta, const cudnnTensorDescriptor_t dest_desc,
    void *dest_data) {
  NVK_CUDNN_API_GUARD();
  cudnnTensorTransformDescriptor_t transform = NULL;
  cudnnStatus_t status = validate_transform_descriptor(candidate, &transform);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (!transform->configured || !alpha || !beta) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  if (transform->nb_dims != 4u && transform->nb_dims != 5u) {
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
  if (src_view.rank != (int)transform->nb_dims ||
      dest_view.rank != (int)transform->nb_dims) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }
  if ((src_view.format != CUDNN_TENSOR_NCHW &&
       src_view.format != CUDNN_TENSOR_NHWC) ||
      dest_view.format != transform->dest_format) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }

  if (transform_has_folding(transform)) {
    if (transform->nb_dims == 5u) {
      status = transform_tensor_fold_unfold_rank5(
          handle, transform, alpha, src_desc, src_data, beta, dest_desc,
          dest_data, &src_view, &dest_view);
      goto done;
    }
    if (transform->nb_dims != 4u) {
      status = CUDNN_STATUS_NOT_SUPPORTED;
      goto done;
    }
    status = transform_tensor_fold_unfold(
        handle, transform, alpha, src_desc, src_data, beta, dest_desc,
        dest_data, &src_view, &dest_view);
    goto done;
  }

  bool shape_matches_without_padding = true;
  for (uint32_t axis = 0; axis < transform->nb_dims; ++axis) {
    if (src_view.dimensions[axis] != dest_view.dimensions[axis])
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

  if (transform->nb_dims == 5u) {
    status = transform_tensor_padding_rank5(
        handle, transform, alpha, src_desc, src_data, beta, dest_desc,
        dest_data, &src_view, &dest_view);
    goto done;
  }

  if (transform->nb_dims != 4u) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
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
  NVK_CUDNN_API_GUARD();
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
