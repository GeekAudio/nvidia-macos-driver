#include "cudnn_error_internal.h"
#include "cudnn_api_lock.h"
#include "cudnn_pooling_internal.h"

#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

struct cudnnPoolingStruct {
  cudnnPoolingMode_t mode;
  cudnnNanPropagation_t nan_propagation;
  int spatial_rank;
  int window_d;
  int pad_d;
  int stride_d;
  int window_h;
  int window_w;
  int pad_h;
  int pad_w;
  int stride_h;
  int stride_w;
  bool configured;
  struct cudnnPoolingStruct *next;
};

static cudnnPoolingDescriptor_t g_poolings;

static cudnnPoolingDescriptor_t
find_pooling(cudnnPoolingDescriptor_t candidate) {
  for (cudnnPoolingDescriptor_t item = g_poolings; item; item = item->next)
    if (item == candidate)
      return item;
  return NULL;
}

static bool pooling_mode_valid(cudnnPoolingMode_t mode) {
  return mode == CUDNN_POOLING_MAX ||
         mode == CUDNN_POOLING_AVERAGE_COUNT_INCLUDE_PADDING ||
         mode == CUDNN_POOLING_AVERAGE_COUNT_EXCLUDE_PADDING ||
         mode == CUDNN_POOLING_MAX_DETERMINISTIC;
}

static bool pooling_is_max(cudnnPoolingMode_t mode) {
  return mode == CUDNN_POOLING_MAX ||
         mode == CUDNN_POOLING_MAX_DETERMINISTIC;
}

static cudnnStatus_t pooling_output_extent(int input, int window, int padding,
                                           int stride, int *output) {
  if (!output || input <= 0 || window <= 0 || stride <= 0)
    return CUDNN_STATUS_BAD_PARAM;
  int64_t numerator = (int64_t)input + 2 * (int64_t)padding - window;
  int64_t extent = numerator / stride + 1;
  if (extent <= 0 || extent > INT_MAX)
    return CUDNN_STATUS_BAD_PARAM;
  *output = (int)extent;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t pooling_output_dims(
    const cudnnPoolingDescriptor_t pool,
    const nvk_cudnn_pooling_tensor_view *input, int *n, int *c, int *h,
    int *w) {
  if (!pool || !pool->configured || pool->spatial_rank != 2 ||
      !input || input->rank != 4 || !n || !c || !h || !w)
    return CUDNN_STATUS_BAD_PARAM;
  int output_h = 0;
  int output_w = 0;
  cudnnStatus_t status = pooling_output_extent(
      input->dimensions[3], pool->window_h, pool->pad_h, pool->stride_h,
      &output_h);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = pooling_output_extent(input->dimensions[4], pool->window_w,
                                 pool->pad_w, pool->stride_w, &output_w);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  *n = input->dimensions[0];
  *c = input->dimensions[1];
  *h = output_h;
  *w = output_w;
  return CUDNN_STATUS_SUCCESS;
}

static bool pooling_dimensions_equal(const nvk_cudnn_pooling_tensor_view *a,
                                     const nvk_cudnn_pooling_tensor_view *b) {
  if (a->rank != b->rank)
    return false;
  for (size_t axis = 0; axis < 5; ++axis)
    if (a->dimensions[axis] != b->dimensions[axis])
      return false;
  return true;
}

static bool pooling_strides_equal(const nvk_cudnn_pooling_tensor_view *a,
                                  const nvk_cudnn_pooling_tensor_view *b) {
  for (size_t axis = 0; axis < 5; ++axis)
    if (a->strides[axis] != b->strides[axis])
      return false;
  return true;
}

static cudnnStatus_t pooling_validate_tensor(
    cudnnTensorDescriptor_t desc, bool output,
    nvk_cudnn_pooling_tensor_view *view, size_t *span) {
  cudnnStatus_t status =
      nvk_cudnn_pooling_internal_tensor_view(desc, view);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (!nvk_cudnn_float_storage_bytes(view->data_type))
    return CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
  if (view->format != CUDNN_TENSOR_NCHW &&
      view->format != CUDNN_TENSOR_NHWC)
    return CUDNN_STATUS_NOT_SUPPORTED_LAYOUT;
  for (size_t axis = 0; axis < 5; ++axis) {
    if (axis == 2 && view->rank == 4)
      continue;
    if (view->dimensions[axis] <= 0 || view->strides[axis] <= 0)
      return CUDNN_STATUS_BAD_PARAM;
  }
  return nvk_cudnn_pooling_internal_tensor_span(desc, output, span);
}

static cudnnStatus_t pooling_validate_device_pointer(const void *pointer,
                                                     size_t span,
                                                     cudnnDataType_t storage_type) {
  if (!pointer)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  const size_t alignment = nvk_cudnn_float_storage_bytes(storage_type);
  if (((uintptr_t)pointer & (alignment - 1u)) != 0)
    return CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER;
  return nvk_cudnn_pooling_internal_validate_device_span(pointer, span);
}

static cudnnStatus_t pooling_element_count(
    const nvk_cudnn_pooling_tensor_view *view, uint64_t *count) {
  if (!view || !count)
    return CUDNN_STATUS_BAD_PARAM;
  uint64_t product = 1;
  for (size_t axis = 0; axis < 5; ++axis) {
    uint32_t dim = (uint32_t)view->dimensions[axis];
    if (dim == 0 || product > UINT64_C(0x80000000) / dim)
      return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    product *= dim;
  }
  *count = product;
  return CUDNN_STATUS_SUCCESS;
}

static void pooling_copy_strides(uint32_t output[4],
                                const nvk_cudnn_pooling_tensor_view *view) {
  output[0] = (uint32_t)view->strides[0];
  output[1] = (uint32_t)view->strides[1];
  output[2] = (uint32_t)view->strides[3];
  output[3] = (uint32_t)view->strides[4];
}

static cudnnStatus_t pooling_validate_no_overlap(
    const void *output, size_t output_span, const void *input,
    size_t input_span) {
  if (nvk_cudnn_pooling_internal_ranges_overlap(
          output, output_span, input, input_span))
    return CUDNN_STATUS_BAD_PARAM;
  return CUDNN_STATUS_SUCCESS;
}

static bool pooling_axis_windows_intersect_input(int input_dim,
                                                 int output_dim, int window,
                                                 int padding, int stride) {
  if (input_dim <= 0 || output_dim <= 0 || window <= 0 || stride <= 0)
    return false;
  int64_t first_start = -(int64_t)padding;
  int64_t last_start = (int64_t)(output_dim - 1) * stride - padding;
  return first_start + window > 0 && last_start < input_dim;
}

static bool pooling_all_windows_intersect_input(
    const nvk_cudnn_pooling_tensor_view *input,
    const nvk_cudnn_pooling_tensor_view *output,
    const cudnnPoolingDescriptor_t pool) {
  return pooling_axis_windows_intersect_input(
             input->dimensions[2], output->dimensions[2], pool->window_d,
             pool->pad_d, pool->stride_d) &&
         pooling_axis_windows_intersect_input(
             input->dimensions[3], output->dimensions[3], pool->window_h,
             pool->pad_h, pool->stride_h) &&
         pooling_axis_windows_intersect_input(
             input->dimensions[4], output->dimensions[4], pool->window_w,
             pool->pad_w, pool->stride_w);
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnCreatePoolingDescriptor(cudnnPoolingDescriptor_t *pooling_desc) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = nvk_cudnn_pooling_internal_require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (!pooling_desc) {
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    goto done;
  }
  *pooling_desc = NULL;
  cudnnPoolingDescriptor_t desc = calloc(1, sizeof(*desc));
  if (!desc) {
    status = CUDNN_STATUS_ALLOC_FAILED;
    goto done;
  }
  desc->next = g_poolings;
  g_poolings = desc;
  *pooling_desc = desc;
  status = CUDNN_STATUS_SUCCESS;
done:
  nvk_cudnn_error_record(status, "cudnnCreatePoolingDescriptor", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnDestroyPoolingDescriptor(cudnnPoolingDescriptor_t candidate) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = nvk_cudnn_pooling_internal_require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  cudnnPoolingDescriptor_t desc = find_pooling(candidate);
  if (!desc) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  cudnnPoolingDescriptor_t *link = &g_poolings;
  while (*link && *link != desc)
    link = &(*link)->next;
  *link = desc->next;
  free(desc);
  status = CUDNN_STATUS_SUCCESS;
done:
  nvk_cudnn_error_record(status, "cudnnDestroyPoolingDescriptor", NULL);
  return status;
}

static cudnnStatus_t set_pooling_nd(cudnnPoolingDescriptor_t candidate,
                                     cudnnPoolingMode_t mode, cudnnNanPropagation_t nan,
                                     int rank, const int window[], const int padding[],
                                     const int strides[]) {
  cudnnStatus_t status = nvk_cudnn_pooling_internal_require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  cudnnPoolingDescriptor_t desc = find_pooling(candidate);
  if (!desc || !pooling_mode_valid(mode) || !window || !padding || !strides ||
      (nan != CUDNN_NOT_PROPAGATE_NAN && nan != CUDNN_PROPAGATE_NAN) ||
      (rank != 2 && rank != 3))
    return CUDNN_STATUS_BAD_PARAM;
  uint64_t window_count = 1;
  for (int axis = 0; axis < rank; ++axis) {
    if (window[axis] <= 0 || strides[axis] <= 0)
      return CUDNN_STATUS_BAD_PARAM;
    if (window_count > (uint64_t)INT64_MAX / (uint64_t)window[axis])
      return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    window_count *= (uint64_t)window[axis];
  }
  const int h = rank - 2;
  desc->mode = mode;
  desc->nan_propagation = nan;
  desc->spatial_rank = rank;
  desc->window_d = rank == 3 ? window[0] : 1;
  desc->pad_d = rank == 3 ? padding[0] : 0;
  desc->stride_d = rank == 3 ? strides[0] : 1;
  desc->window_h = window[h];
  desc->window_w = window[h + 1];
  desc->pad_h = padding[h];
  desc->pad_w = padding[h + 1];
  desc->stride_h = strides[h];
  desc->stride_w = strides[h + 1];
  desc->configured = true;
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSetPoolingNdDescriptor(
    cudnnPoolingDescriptor_t candidate, cudnnPoolingMode_t mode,
    cudnnNanPropagation_t nan, int rank, const int window[],
    const int padding[], const int strides[]) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = set_pooling_nd(candidate, mode, nan, rank, window, padding, strides);
  nvk_cudnn_error_record(status, "cudnnSetPoolingNdDescriptor", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSetPooling2dDescriptor(
    cudnnPoolingDescriptor_t candidate, cudnnPoolingMode_t mode,
    cudnnNanPropagation_t nan, int window_h, int window_w, int pad_h, int pad_w,
    int stride_h, int stride_w) {
  NVK_CUDNN_API_GUARD();
  const int window[] = {window_h, window_w};
  const int padding[] = {pad_h, pad_w};
  const int strides[] = {stride_h, stride_w};
  cudnnStatus_t status = set_pooling_nd(candidate, mode, nan, 2, window, padding, strides);
  nvk_cudnn_error_record(status, "cudnnSetPooling2dDescriptor", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetPoolingNdDescriptor(
    const cudnnPoolingDescriptor_t candidate, int capacity, cudnnPoolingMode_t *mode,
    cudnnNanPropagation_t *nan, int *rank, int window[], int padding[], int strides[]) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = nvk_cudnn_pooling_internal_require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  cudnnPoolingDescriptor_t desc = find_pooling(candidate);
  if (!desc || !desc->configured || capacity < desc->spatial_rank || !mode ||
      !nan || !rank || !window || !padding || !strides)
    return CUDNN_STATUS_BAD_PARAM;
  const int h = desc->spatial_rank - 2;
  if (h == 1) {
    window[0] = desc->window_d;
    padding[0] = desc->pad_d;
    strides[0] = desc->stride_d;
  }
  window[h] = desc->window_h;
  padding[h] = desc->pad_h;
  strides[h] = desc->stride_h;
  window[h + 1] = desc->window_w;
  padding[h + 1] = desc->pad_w;
  strides[h + 1] = desc->stride_w;
  *mode = desc->mode;
  *nan = desc->nan_propagation;
  *rank = desc->spatial_rank;
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetPooling2dDescriptor(const cudnnPoolingDescriptor_t candidate,
                            cudnnPoolingMode_t *mode,
                            cudnnNanPropagation_t *nan_propagation,
                            int *window_h, int *window_w, int *pad_h,
                            int *pad_w, int *stride_h, int *stride_w) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = nvk_cudnn_pooling_internal_require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (!mode || !nan_propagation || !window_h || !window_w || !pad_h ||
      !pad_w || !stride_h || !stride_w) {
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    goto done;
  }
  cudnnPoolingDescriptor_t desc = find_pooling((cudnnPoolingDescriptor_t)candidate);
  if (!desc || !desc->configured || desc->spatial_rank != 2) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  *mode = desc->mode;
  *nan_propagation = desc->nan_propagation;
  *window_h = desc->window_h;
  *window_w = desc->window_w;
  *pad_h = desc->pad_h;
  *pad_w = desc->pad_w;
  *stride_h = desc->stride_h;
  *stride_w = desc->stride_w;
  status = CUDNN_STATUS_SUCCESS;
done:
  nvk_cudnn_error_record(status, "cudnnGetPooling2dDescriptor", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetPooling2dForwardOutputDim(
    const cudnnPoolingDescriptor_t candidate,
    const cudnnTensorDescriptor_t input_desc, int *n, int *c, int *h,
    int *w) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = nvk_cudnn_pooling_internal_require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (!n || !c || !h || !w) {
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    goto done;
  }
  cudnnPoolingDescriptor_t pool =
      find_pooling((cudnnPoolingDescriptor_t)candidate);
  nvk_cudnn_pooling_tensor_view input;
  status = nvk_cudnn_pooling_internal_tensor_view(
      (cudnnTensorDescriptor_t)input_desc, &input);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  int out_n = 0, out_c = 0, out_h = 0, out_w = 0;
  status = pooling_output_dims(pool, &input, &out_n, &out_c, &out_h, &out_w);
  if (status == CUDNN_STATUS_SUCCESS) {
    *n = out_n;
    *c = out_c;
    *h = out_h;
    *w = out_w;
  }
done:
  nvk_cudnn_error_record(status, "cudnnGetPooling2dForwardOutputDim", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetPoolingNdForwardOutputDim(
    const cudnnPoolingDescriptor_t candidate, const cudnnTensorDescriptor_t input_desc,
    int rank, int output[]) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = nvk_cudnn_pooling_internal_require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  cudnnPoolingDescriptor_t pool = find_pooling(candidate);
  if (!pool || !pool->configured || !output || rank != pool->spatial_rank + 2)
    return CUDNN_STATUS_BAD_PARAM;
  nvk_cudnn_pooling_tensor_view input;
  status = nvk_cudnn_pooling_internal_tensor_view(input_desc, &input);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (input.rank != rank)
    return CUDNN_STATUS_BAD_PARAM;
  const int h = rank - 2;
  int dims[5] = {input.dimensions[0], input.dimensions[1]};
  if (rank == 5) {
    status = pooling_output_extent(input.dimensions[2], pool->window_d, pool->pad_d,
                                   pool->stride_d, &dims[2]);
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
  }
  status = pooling_output_extent(input.dimensions[3], pool->window_h, pool->pad_h,
                                 pool->stride_h, &dims[h]);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = pooling_output_extent(input.dimensions[4], pool->window_w, pool->pad_w,
                                 pool->stride_w, &dims[h + 1]);
  if (status == CUDNN_STATUS_SUCCESS)
    memcpy(output, dims, (size_t)rank * sizeof(int));
  return status;
}

static nvk_cudnn_pooling_depth pooling_depth(
    const cudnnPoolingDescriptor_t pool, const nvk_cudnn_pooling_tensor_view *x,
    const nvk_cudnn_pooling_tensor_view *y, const nvk_cudnn_pooling_tensor_view *dy,
    const nvk_cudnn_pooling_tensor_view *dx) {
  return (nvk_cudnn_pooling_depth){
      .input = (uint32_t)x->dimensions[2], .output = (uint32_t)y->dimensions[2],
      .x_stride = (uint32_t)x->strides[2], .y_stride = (uint32_t)y->strides[2],
      .dy_stride = dy ? (uint32_t)dy->strides[2] : 0,
      .dx_stride = dx ? (uint32_t)dx->strides[2] : 0,
      .window = pool->window_d, .pad = pool->pad_d, .stride = pool->stride_d};
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnPoolingForward(cudnnHandle_t handle,
                    const cudnnPoolingDescriptor_t pool_candidate,
                    const void *alpha, const cudnnTensorDescriptor_t x_desc,
                    const void *x, const void *beta,
                    const cudnnTensorDescriptor_t y_desc, void *y) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status =
      nvk_cudnn_pooling_internal_validate_handle(handle);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  cudnnPoolingDescriptor_t pool =
      find_pooling((cudnnPoolingDescriptor_t)pool_candidate);
  if (!pool || !pool->configured || !alpha || !beta || !x || !y) {
    status = (!alpha || !beta || !x || !y)
                 ? CUDNN_STATUS_BAD_PARAM_NULL_POINTER
                 : CUDNN_STATUS_BAD_PARAM;
    goto done;
  }

  nvk_cudnn_pooling_tensor_view xv, yv;
  size_t x_span = 0, y_span = 0;
  status = pooling_validate_tensor((cudnnTensorDescriptor_t)x_desc, false,
                                   &xv, &x_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = pooling_validate_tensor((cudnnTensorDescriptor_t)y_desc, true,
                                   &yv, &y_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (xv.rank != pool->spatial_rank + 2 || yv.rank != xv.rank ||
      xv.data_type != yv.data_type || xv.dimensions[0] != yv.dimensions[0] ||
      xv.dimensions[1] != yv.dimensions[1]) {
    status = CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    goto done;
  }
  if (!pooling_all_windows_intersect_input(&xv, &yv, pool)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }

  status = pooling_validate_device_pointer(x, x_span, xv.data_type);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = pooling_validate_device_pointer(y, y_span, yv.data_type);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = pooling_validate_no_overlap(y, y_span, x, x_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  uint64_t work_items = 0;
  status = pooling_element_count(&yv, &work_items);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  nvk_cudnn_pooling_params params;
  memset(&params, 0, sizeof(params));
  params.x = (uint64_t)(uintptr_t)x;
  params.y = (uint64_t)(uintptr_t)y;
  params.n = (uint32_t)xv.dimensions[0];
  params.c = (uint32_t)xv.dimensions[1];
  params.x_h = (uint32_t)xv.dimensions[3];
  params.x_w = (uint32_t)xv.dimensions[4];
  params.y_h = (uint32_t)yv.dimensions[3];
  params.y_w = (uint32_t)yv.dimensions[4];
  pooling_copy_strides(params.x_strides, &xv);
  pooling_copy_strides(params.y_strides, &yv);
  params.window_h = pool->window_h;
  params.window_w = pool->window_w;
  params.pad_h = pool->pad_h;
  params.pad_w = pool->pad_w;
  params.stride_h = pool->stride_h;
  params.stride_w = pool->stride_w;
  params.mode = (uint32_t)pool->mode;
  params.direction = NVK_CUDNN_POOLING_FORWARD;
  params.nan_propagation =
      pool->nan_propagation == CUDNN_PROPAGATE_NAN ? 1u : 0u;
  memcpy(&params.alpha, alpha, sizeof(params.alpha));
  memcpy(&params.beta, beta, sizeof(params.beta));
  const nvk_cudnn_pooling_depth depth = pooling_depth(pool, &xv, &yv, NULL, NULL);
  status = nvk_cudnn_pooling_internal_launch(handle, &params, xv.data_type, work_items,
                                            pool->spatial_rank == 3 ? &depth : NULL);
done:
  nvk_cudnn_error_record(status, "cudnnPoolingForward", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnPoolingBackward(cudnnHandle_t handle,
                     const cudnnPoolingDescriptor_t pool_candidate,
                     const void *alpha, const cudnnTensorDescriptor_t y_desc,
                     const void *y, const cudnnTensorDescriptor_t dy_desc,
                     const void *dy, const cudnnTensorDescriptor_t x_desc,
                     const void *x, const void *beta,
                     const cudnnTensorDescriptor_t dx_desc, void *dx) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status =
      nvk_cudnn_pooling_internal_validate_handle(handle);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  cudnnPoolingDescriptor_t pool =
      find_pooling((cudnnPoolingDescriptor_t)pool_candidate);
  if (!pool || !pool->configured || !alpha || !beta || !dy || !dx) {
    status = (!alpha || !beta || !dy || !dx)
                 ? CUDNN_STATUS_BAD_PARAM_NULL_POINTER
                 : CUDNN_STATUS_BAD_PARAM;
    goto done;
  }

  bool is_max = pooling_is_max(pool->mode);
  if ((is_max && (!x_desc || !x || !y_desc || !y)) ||
      ((x_desc == NULL) != (x == NULL)) ||
      ((y_desc == NULL) != (y == NULL))) {
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    goto done;
  }

  nvk_cudnn_pooling_tensor_view dyv, dxv, xv, yv;
  size_t dy_span = 0, dx_span = 0, x_span = 0, y_span = 0;
  status = pooling_validate_tensor((cudnnTensorDescriptor_t)dy_desc, false,
                                   &dyv, &dy_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = pooling_validate_tensor((cudnnTensorDescriptor_t)dx_desc, true,
                                   &dxv, &dx_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (x_desc) {
    status = pooling_validate_tensor((cudnnTensorDescriptor_t)x_desc, false,
                                     &xv, &x_span);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
    if (!pooling_dimensions_equal(&xv, &dxv) ||
        xv.data_type != dxv.data_type) {
      status = CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
      goto done;
    }
  } else {
    xv = dxv;
  }
  if (y_desc) {
    status = pooling_validate_tensor((cudnnTensorDescriptor_t)y_desc, false,
                                     &yv, &y_span);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
    if (!pooling_dimensions_equal(&yv, &dyv) ||
        yv.data_type != dyv.data_type) {
      status = CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
      goto done;
    }
  } else {
    yv = dyv;
  }
  if (!pooling_dimensions_equal(&dyv, &yv) ||
      dxv.data_type != dyv.data_type) {
    status = CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    goto done;
  }
  if ((y_desc && !pooling_strides_equal(&yv, &dyv)) ||
      (x_desc && !pooling_strides_equal(&xv, &dxv))) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  if (dxv.rank != pool->spatial_rank + 2 || dyv.rank != dxv.rank ||
      dyv.dimensions[0] != dxv.dimensions[0] ||
      dyv.dimensions[1] != dxv.dimensions[1]) {
    status = CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    goto done;
  }
  if (!pooling_all_windows_intersect_input(&dxv, &dyv, pool)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }

  status = pooling_validate_device_pointer(dy, dy_span, dyv.data_type);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = pooling_validate_device_pointer(dx, dx_span, dxv.data_type);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (x) {
    status = pooling_validate_device_pointer(x, x_span, xv.data_type);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  if (y) {
    status = pooling_validate_device_pointer(y, y_span, yv.data_type);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  status = pooling_validate_no_overlap(dx, dx_span, dy, dy_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (x) {
    status = pooling_validate_no_overlap(dx, dx_span, x, x_span);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  if (y) {
    status = pooling_validate_no_overlap(dx, dx_span, y, y_span);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }

  uint64_t work_items = 0;
  status = pooling_element_count(&dxv, &work_items);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  nvk_cudnn_pooling_params params;
  memset(&params, 0, sizeof(params));
  params.x = x ? (uint64_t)(uintptr_t)x : 0;
  params.y = y ? (uint64_t)(uintptr_t)y : 0;
  params.dy = (uint64_t)(uintptr_t)dy;
  params.dx = (uint64_t)(uintptr_t)dx;
  params.n = (uint32_t)dxv.dimensions[0];
  params.c = (uint32_t)dxv.dimensions[1];
  params.x_h = (uint32_t)dxv.dimensions[3];
  params.x_w = (uint32_t)dxv.dimensions[4];
  params.y_h = (uint32_t)dyv.dimensions[3];
  params.y_w = (uint32_t)dyv.dimensions[4];
  pooling_copy_strides(params.x_strides, &xv);
  pooling_copy_strides(params.y_strides, &yv);
  pooling_copy_strides(params.dy_strides, &dyv);
  pooling_copy_strides(params.dx_strides, &dxv);
  params.window_h = pool->window_h;
  params.window_w = pool->window_w;
  params.pad_h = pool->pad_h;
  params.pad_w = pool->pad_w;
  params.stride_h = pool->stride_h;
  params.stride_w = pool->stride_w;
  params.mode = (uint32_t)pool->mode;
  params.direction = NVK_CUDNN_POOLING_BACKWARD;
  params.nan_propagation =
      pool->nan_propagation == CUDNN_PROPAGATE_NAN ? 1u : 0u;
  memcpy(&params.alpha, alpha, sizeof(params.alpha));
  memcpy(&params.beta, beta, sizeof(params.beta));
  const nvk_cudnn_pooling_depth depth = pooling_depth(pool, &xv, &yv, &dyv, &dxv);
  status = nvk_cudnn_pooling_internal_launch(handle, &params, dxv.data_type, work_items,
                                            pool->spatial_rank == 3 ? &depth : NULL);
done:
  nvk_cudnn_error_record(status, "cudnnPoolingBackward", NULL);
  return status;
}
