#define _DARWIN_C_SOURCE 1
#include "cudnn_graph_plan.h"
#include "cudnn_backend_internal.h"
#include "cudnn_error_internal.h"
#include "cudnn_pointwise_internal.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct graph_variant_pack {
  const int64_t *uids;
  void *const *data_pointers;
  int64_t count;
  void *workspace;
  bool has_workspace;
} graph_variant_pack;

typedef struct graph_tensor_binding {
  int64_t uid;
  bool is_virtual;
  size_t storage_bytes;
  size_t workspace_offset;
  size_t byte_alignment;
  void *data;
  CUdeviceptr allocation_base;
  size_t allocation_size;
} graph_tensor_binding;

typedef struct pointwise_arguments {
  int32_t output_dimensions[4];
  int32_t x_strides[4];
  int32_t b_strides[4];
  nvk_cudnn_pointwise_kind kind;
} pointwise_arguments;

typedef struct prepared_graph_node {
  cudnnTensorDescriptor_t x;
  cudnnTensorDescriptor_t b;
  cudnnTensorDescriptor_t y;
  cudnnTensorDescriptor_t dx;
  cudnnFilterDescriptor_t w;
  cudnnFilterDescriptor_t dw;
  cudnnConvolutionDescriptor_t convolution;
} prepared_graph_node;

static bool add_size(size_t left, size_t right, size_t *sum)
{
  if (right > SIZE_MAX - left)
    return false;
  *sum = left + right;
  return true;
}

static cudnnStatus_t backend_status(cudnnBackendDescriptor_t descriptor,
                                    cudnnBackendDescriptorType_t type,
                                    struct cudnnBackendDescriptorStruct **entry)
{
  return nvk_cudnn_backend_lookup(descriptor, type, true, entry);
}

static cudnnStatus_t get_attribute(cudnnBackendDescriptor_t descriptor,
                                   cudnnBackendAttributeName_t name,
                                   cudnnBackendAttributeType_t type,
                                   const void **values,
                                   int64_t *count)
{
  return nvk_cudnn_backend_get_attribute_data(descriptor, name, type,
                                               values, count);
}

static cudnnStatus_t read_variant_pack(cudnnBackendDescriptor_t descriptor,
                                       graph_variant_pack *pack,
                                       struct cudnnBackendDescriptorStruct **entry)
{
  if (!pack)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  memset(pack, 0, sizeof(*pack));
  cudnnStatus_t status = backend_status(
      descriptor, CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR, entry);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;

  const void *uids = NULL;
  const void *pointers = NULL;
  int64_t uid_count = 0;
  int64_t pointer_count = 0;
  status = get_attribute(descriptor, CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS,
                         CUDNN_TYPE_INT64, &uids, &uid_count);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = get_attribute(descriptor, CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS,
                         CUDNN_TYPE_VOID_PTR, &pointers, &pointer_count);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (uid_count < 0 || pointer_count != uid_count ||
      (uid_count != 0 && (!uids || !pointers)))
    return CUDNN_STATUS_BAD_PARAM;
  pack->uids = uids;
  pack->data_pointers = pointers;
  pack->count = uid_count;

  const void *workspace = NULL;
  int64_t workspace_count = 0;
  status = get_attribute(descriptor, CUDNN_ATTR_VARIANT_PACK_WORKSPACE,
                         CUDNN_TYPE_VOID_PTR, &workspace, &workspace_count);
  if (status == CUDNN_STATUS_SUCCESS) {
    if (workspace_count != 1 || !workspace)
      return CUDNN_STATUS_BAD_PARAM;
    pack->workspace = *(void *const *)workspace;
    pack->has_workspace = true;
  } else if (status != CUDNN_STATUS_NOT_SUPPORTED &&
             status != CUDNN_STATUS_BAD_PARAM) {
    return status;
  }

  for (int64_t index = 0; index < uid_count; ++index) {
    if (!pack->data_pointers[index])
      return CUDNN_STATUS_BAD_PARAM;
    for (int64_t prior = 0; prior < index; ++prior) {
      if (pack->uids[prior] == pack->uids[index])
        return CUDNN_STATUS_BAD_PARAM_DUPLICATED_ENTRIES;
    }
  }
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t validate_device_span(CUdeviceptr pointer, size_t bytes,
                                          CUcontext context,
                                          size_t required_alignment,
                                          CUdeviceptr *allocation_base,
                                          size_t *allocation_size)
{
  if (!pointer)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  if (bytes == 0 || bytes > UINTPTR_MAX - (uintptr_t)pointer)
    return CUDNN_STATUS_BAD_PARAM;
  if (required_alignment < _Alignof(float))
    required_alignment = _Alignof(float);
  if ((required_alignment & (required_alignment - 1u)) != 0 ||
      pointer % required_alignment != 0)
    return CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER;

  CUdeviceptr base = 0;
  size_t size = 0;
  CUresult result = cuMemGetAddressRange_v2(&base, &size, pointer);
  if (result != CUDA_SUCCESS)
    return result == CUDA_ERROR_OUT_OF_MEMORY
               ? CUDNN_STATUS_INTERNAL_ERROR_DEVICE_ALLOCATION_FAILED
               : CUDNN_STATUS_BAD_PARAM;
  if (pointer < base || pointer - base > size ||
      bytes > size - (size_t)(pointer - base))
    return CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND;

  CUcontext pointer_context = NULL;
  result = cuPointerGetAttribute(&pointer_context,
                                 CU_POINTER_ATTRIBUTE_CONTEXT, pointer);
  if (result != CUDA_SUCCESS)
    return CUDNN_STATUS_BAD_PARAM;
  if (pointer_context != context)
    return CUDNN_STATUS_BAD_PARAM_STREAM_MISMATCH;
  if (allocation_base)
    *allocation_base = base;
  if (allocation_size)
    *allocation_size = size;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t append_tensor(graph_tensor_binding *bindings,
                                  size_t *binding_count,
                                  size_t binding_capacity,
                                  const nvk_cudnn_tensor_view *tensor)
{
  if (!tensor->present)
    return CUDNN_STATUS_SUCCESS;
  if (tensor->storage_bytes == 0)
    return CUDNN_STATUS_BAD_PARAM;
  for (size_t index = 0; index < *binding_count; ++index) {
    graph_tensor_binding *binding = &bindings[index];
    if (binding->uid != tensor->uid)
      continue;
    if (binding->is_virtual != tensor->is_virtual ||
        binding->storage_bytes != tensor->storage_bytes ||
        binding->byte_alignment != tensor->byte_alignment ||
        (binding->is_virtual &&
         binding->workspace_offset != tensor->workspace_offset))
      return CUDNN_STATUS_BAD_PARAM_DUPLICATED_ENTRIES;
    return CUDNN_STATUS_SUCCESS;
  }
  if (*binding_count == binding_capacity)
    return CUDNN_STATUS_INTERNAL_ERROR_UNEXPECTED_VALUE;
  graph_tensor_binding *binding = &bindings[(*binding_count)++];
  memset(binding, 0, sizeof(*binding));
  binding->uid = tensor->uid;
  binding->is_virtual = tensor->is_virtual;
  binding->storage_bytes = tensor->storage_bytes;
  binding->workspace_offset = tensor->workspace_offset;
  binding->byte_alignment = tensor->byte_alignment;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t collect_bindings(cudnnBackendDescriptor_t plan,
                                      const nvk_cudnn_graph_plan_view *view,
                                      graph_tensor_binding **bindings_out,
                                      size_t *binding_count_out)
{
  if (view->node_count == 0 || view->node_count > SIZE_MAX / 6u ||
      view->node_count * 6u > SIZE_MAX / sizeof(graph_tensor_binding))
    return CUDNN_STATUS_NOT_SUPPORTED;
  size_t capacity = view->node_count * 6u;
  graph_tensor_binding *bindings = calloc(capacity, sizeof(*bindings));
  if (!bindings)
    return CUDNN_STATUS_INTERNAL_ERROR_HOST_ALLOCATION_FAILED;

  size_t count = 0;
  for (size_t index = 0; index < view->node_count; ++index) {
    nvk_cudnn_graph_node_view node;
    cudnnStatus_t status = nvk_cudnn_plan_get_node(plan, index, &node);
    if (status != CUDNN_STATUS_SUCCESS) {
      free(bindings);
      return status;
    }
    const nvk_cudnn_tensor_view *tensors[] = {
        &node.x, &node.b, &node.w, &node.y, &node.dx, &node.dw};
    for (size_t tensor_index = 0;
         tensor_index < sizeof(tensors) / sizeof(tensors[0]);
         ++tensor_index) {
      status = append_tensor(bindings, &count, capacity,
                             tensors[tensor_index]);
      if (status != CUDNN_STATUS_SUCCESS) {
        free(bindings);
        return status;
      }
    }
  }
  *bindings_out = bindings;
  *binding_count_out = count;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t validate_uid_coverage(
    const graph_tensor_binding *bindings, size_t binding_count,
    const graph_variant_pack *pack)
{
  for (size_t index = 0; index < binding_count; ++index) {
    if (bindings[index].is_virtual)
      continue;
    bool found = false;
    for (int64_t pack_index = 0; pack_index < pack->count; ++pack_index) {
      if (pack->uids[pack_index] == bindings[index].uid) {
        found = true;
        break;
      }
    }
    if (!found)
      return CUDNN_STATUS_BAD_PARAM;
  }
  for (int64_t pack_index = 0; pack_index < pack->count; ++pack_index) {
    bool found = false;
    for (size_t binding_index = 0; binding_index < binding_count;
         ++binding_index) {
      if (!bindings[binding_index].is_virtual &&
          bindings[binding_index].uid == pack->uids[pack_index]) {
        found = true;
        break;
      }
    }
    if (!found)
      return CUDNN_STATUS_BAD_PARAM;
  }
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t bind_and_validate_tensors(
    graph_tensor_binding *bindings, size_t binding_count,
    const graph_variant_pack *pack, void *workspace,
    size_t workspace_size, CUcontext context)
{
  if (workspace_size != 0 && !workspace)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  CUdeviceptr workspace_base = (CUdeviceptr)(uintptr_t)workspace;
  if (workspace_size != 0) {
    if (workspace_size > UINTPTR_MAX - (uintptr_t)workspace)
      return CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND;
    cudnnStatus_t status = validate_device_span(workspace_base, workspace_size,
                                                context, _Alignof(float),
                                                NULL, NULL);
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
  }

  for (size_t index = 0; index < binding_count; ++index) {
    graph_tensor_binding *binding = &bindings[index];
    if (binding->is_virtual) {
      size_t end = 0;
      if (!add_size(binding->workspace_offset, binding->storage_bytes, &end) ||
          end > workspace_size)
        return CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND;
      binding->data = (void *)(uintptr_t)(workspace_base +
                                          binding->workspace_offset);
    } else {
      int64_t pack_index = -1;
      for (int64_t entry = 0; entry < pack->count; ++entry) {
        if (pack->uids[entry] == binding->uid) {
          pack_index = entry;
          break;
        }
      }
      if (pack_index < 0)
        return CUDNN_STATUS_BAD_PARAM;
      binding->data = pack->data_pointers[pack_index];
    }

    cudnnStatus_t status = validate_device_span(
        (CUdeviceptr)(uintptr_t)binding->data, binding->storage_bytes, context,
        binding->byte_alignment, &binding->allocation_base,
        &binding->allocation_size);
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
  }

  for (int64_t pack_index = 0; pack_index < pack->count; ++pack_index) {
    bool found = false;
    for (size_t binding_index = 0; binding_index < binding_count;
         ++binding_index) {
      if (!bindings[binding_index].is_virtual &&
          bindings[binding_index].uid == pack->uids[pack_index]) {
        found = true;
        break;
      }
    }
    if (!found)
      return CUDNN_STATUS_BAD_PARAM;
  }

  /* Different UIDs must not alias. The current plan builder gives each
   * virtual value its own workspace range, so any virtual overlap is invalid
   * too. */
  for (size_t left = 0; left < binding_count; ++left) {
    for (size_t right = left + 1; right < binding_count; ++right) {
      if (bindings[left].uid == bindings[right].uid)
        continue;
      uintptr_t left_begin = (uintptr_t)bindings[left].data;
      uintptr_t right_begin = (uintptr_t)bindings[right].data;
      if (bindings[left].storage_bytes > UINTPTR_MAX - left_begin ||
          bindings[right].storage_bytes > UINTPTR_MAX - right_begin)
        return CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND;
      uintptr_t left_end = left_begin + bindings[left].storage_bytes;
      uintptr_t right_end = right_begin + bindings[right].storage_bytes;
      if (left_begin < right_end && right_begin < left_end)
        return CUDNN_STATUS_BAD_PARAM;
    }
  }
  return CUDNN_STATUS_SUCCESS;
}

static void *resolve_tensor(const graph_tensor_binding *bindings,
                            size_t binding_count,
                            const nvk_cudnn_tensor_view *tensor)
{
  if (!tensor->present)
    return NULL;
  for (size_t index = 0; index < binding_count; ++index) {
    if (bindings[index].uid == tensor->uid)
      return bindings[index].data;
  }
  return NULL;
}

static bool int_value(int64_t value, int *result)
{
  if (value < INT_MIN || value > INT_MAX)
    return false;
  *result = (int)value;
  return true;
}

static bool pointwise_input_geometry(const int32_t dimensions[4],
                                     const int32_t strides[4],
                                     uint32_t *element_count)
{
  uint64_t elements = 1;
  uint64_t maximum_offset = 0;
  for (size_t axis = 0; axis < 4; ++axis) {
    if (dimensions[axis] <= 0 || strides[axis] < 0)
      return false;
    elements *= (uint32_t)dimensions[axis];
    if (elements > UINT32_MAX)
      return false;
    uint64_t extent = (uint64_t)(uint32_t)(dimensions[axis] - 1) *
                      (uint32_t)strides[axis];
    if (extent > UINT32_MAX || maximum_offset > UINT32_MAX - extent)
      return false;
    maximum_offset += extent;
  }
  *element_count = (uint32_t)elements;
  return true;
}

static cudnnStatus_t make_pointwise_arguments(
    const nvk_cudnn_graph_node_view *node, pointwise_arguments *arguments)
{
  if (!node || !arguments || !node->x.present || !node->y.present ||
      node->x.rank != 4 || node->y.rank != 4 ||
      node->x.data_type != CUDNN_DATA_FLOAT ||
      node->y.data_type != CUDNN_DATA_FLOAT ||
      node->y.strides[3] != 1)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;

  switch ((cudnnPointwiseMode_t)node->pointwise_mode) {
  case CUDNN_POINTWISE_ADD:
    arguments->kind = NVK_CUDNN_POINTWISE_ADD;
    break;
  case CUDNN_POINTWISE_MUL:
    arguments->kind = NVK_CUDNN_POINTWISE_MUL;
    break;
  case CUDNN_POINTWISE_RELU_FWD:
    arguments->kind = NVK_CUDNN_POINTWISE_RELU_FWD;
    break;
  default:
    return CUDNN_STATUS_NOT_SUPPORTED;
  }

  if ((arguments->kind != NVK_CUDNN_POINTWISE_RELU_FWD) != node->b.present)
    return CUDNN_STATUS_BAD_PARAM;
  if (node->nan_propagation != 0 && node->nan_propagation != 1)
    return CUDNN_STATUS_NOT_SUPPORTED;
  if (arguments->kind == NVK_CUDNN_POINTWISE_RELU_FWD &&
      (isnan(node->relu_lower) || isnan(node->relu_upper) ||
       node->relu_lower > node->relu_upper ||
       !isfinite(node->relu_lower_slope)))
    return CUDNN_STATUS_BAD_PARAM;

  int64_t expected_stride = 1;
  for (int axis = 3; axis >= 0; --axis) {
    if (node->y.dimensions[axis] <= 0 ||
        node->y.dimensions[axis] > INT32_MAX ||
        node->y.strides[axis] != expected_stride ||
        node->x.dimensions[axis] <= 0 ||
        node->x.dimensions[axis] > node->y.dimensions[axis] ||
        (node->x.dimensions[axis] != node->y.dimensions[axis] &&
         node->x.dimensions[axis] != 1) ||
        node->x.strides[axis] < 0 ||
        node->x.strides[axis] > INT32_MAX)
      return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    arguments->output_dimensions[axis] =
        (int32_t)node->y.dimensions[axis];
    arguments->x_strides[axis] =
        (int32_t)((node->x.dimensions[axis] == 1 &&
                   node->y.dimensions[axis] != 1)
                      ? 0 : node->x.strides[axis]);
    if (expected_stride > INT32_MAX / node->y.dimensions[axis])
      return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    expected_stride *= node->y.dimensions[axis];

    if (node->b.present) {
      if (node->b.rank != 4 || node->b.data_type != CUDNN_DATA_FLOAT ||
          node->b.dimensions[axis] <= 0 ||
          node->b.dimensions[axis] > node->y.dimensions[axis] ||
          (node->b.dimensions[axis] != node->y.dimensions[axis] &&
           node->b.dimensions[axis] != 1) ||
          node->b.strides[axis] < 0 ||
          node->b.strides[axis] > INT32_MAX)
        return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
      arguments->b_strides[axis] =
          (int32_t)((node->b.dimensions[axis] == 1 &&
                     node->y.dimensions[axis] != 1)
                        ? 0 : node->b.strides[axis]);
    } else {
      arguments->b_strides[axis] = 0;
    }
  }

  uint32_t element_count = 0;
  if (!pointwise_input_geometry(arguments->output_dimensions,
                                arguments->x_strides, &element_count) ||
      !pointwise_input_geometry(arguments->output_dimensions,
                                arguments->b_strides, &(uint32_t){0}))
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;

  CUdevice device = 0;
  int max_grid_x = 0;
  CUresult result = cuDeviceGet(&device, 0);
  if (result == CUDA_SUCCESS)
    result = cuDeviceGetAttribute(&max_grid_x,
                                  CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X,
                                  device);
  if (result != CUDA_SUCCESS)
    return CUDNN_STATUS_EXECUTION_FAILED_CUDA_DRIVER;
  if (max_grid_x <= 0 ||
      ((uint64_t)element_count + 127u) / 128u >
          (uint64_t)(unsigned int)max_grid_x)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t create_tensor_descriptor(
    const nvk_cudnn_tensor_view *view,
    cudnnTensorDescriptor_t *descriptor)
{
  if (!view->present || view->rank != 4 ||
      view->data_type != CUDNN_DATA_FLOAT)
    return CUDNN_STATUS_NOT_SUPPORTED;
  int dimensions[4];
  int strides[4];
  for (int axis = 0; axis < 4; ++axis) {
    if (!int_value(view->dimensions[axis], &dimensions[axis]) ||
        !int_value(view->strides[axis], &strides[axis]) ||
        dimensions[axis] <= 0 || strides[axis] <= 0)
      return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  }

  cudnnStatus_t status = cudnnCreateTensorDescriptor(descriptor);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = cudnnSetTensor4dDescriptorEx(
      *descriptor, CUDNN_DATA_FLOAT, dimensions[0], dimensions[1],
      dimensions[2], dimensions[3], strides[0], strides[1], strides[2],
      strides[3]);
  if (status != CUDNN_STATUS_SUCCESS) {
    (void)cudnnDestroyTensorDescriptor(*descriptor);
    *descriptor = NULL;
  }
  return status;
}

static cudnnStatus_t create_filter_descriptor(
    const nvk_cudnn_tensor_view *view,
    cudnnFilterDescriptor_t *descriptor)
{
  if (!view->present || view->rank != 4 ||
      view->data_type != CUDNN_DATA_FLOAT)
    return CUDNN_STATUS_NOT_SUPPORTED;
  int dimensions[4];
  for (int axis = 0; axis < 4; ++axis) {
    if (!int_value(view->dimensions[axis], &dimensions[axis]) ||
        dimensions[axis] <= 0)
      return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  }
  cudnnStatus_t status = cudnnCreateFilterDescriptor(descriptor);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = cudnnSetFilter4dDescriptor(*descriptor, CUDNN_DATA_FLOAT,
                                      CUDNN_TENSOR_NCHW, dimensions[0],
                                      dimensions[1], dimensions[2],
                                      dimensions[3]);
  if (status != CUDNN_STATUS_SUCCESS) {
    (void)cudnnDestroyFilterDescriptor(*descriptor);
    *descriptor = NULL;
  }
  return status;
}

static cudnnStatus_t create_convolution_descriptor(
    const nvk_cudnn_convolution_view *view,
    cudnnConvolutionDescriptor_t *descriptor)
{
  if (view->spatial_dimensions != 2 || view->group_count <= 0 ||
      view->compute_type != CUDNN_DATA_FLOAT ||
      view->pre_padding[0] != view->post_padding[0] ||
      view->pre_padding[1] != view->post_padding[1])
    return CUDNN_STATUS_NOT_SUPPORTED;
  int padding[2], stride[2], dilation[2];
  for (int axis = 0; axis < 2; ++axis) {
    if (!int_value(view->pre_padding[axis], &padding[axis]) ||
        !int_value(view->stride[axis], &stride[axis]) ||
        !int_value(view->dilation[axis], &dilation[axis]) ||
        padding[axis] < 0 || stride[axis] <= 0 || dilation[axis] <= 0)
      return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  }
  if (view->mode != CUDNN_CONVOLUTION &&
      view->mode != CUDNN_CROSS_CORRELATION)
    return CUDNN_STATUS_NOT_SUPPORTED;

  cudnnStatus_t status = cudnnCreateConvolutionDescriptor(descriptor);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = cudnnSetConvolution2dDescriptor(
      *descriptor, padding[0], padding[1], stride[0], stride[1],
      dilation[0], dilation[1], view->mode, CUDNN_DATA_FLOAT);
  if (status == CUDNN_STATUS_SUCCESS)
    status = cudnnSetConvolutionGroupCount(*descriptor, view->group_count);
  if (status != CUDNN_STATUS_SUCCESS) {
    (void)cudnnDestroyConvolutionDescriptor(*descriptor);
    *descriptor = NULL;
  }
  return status;
}

static cudnnStatus_t prepare_node(cudnnHandle_t handle,
                                 const nvk_cudnn_graph_node_view *node,
                                 prepared_graph_node *prepared)
{
  cudnnStatus_t status;
  memset(prepared, 0, sizeof(*prepared));
  switch (node->op_kind) {
  case NVK_CUDNN_GRAPH_CONVOLUTION_FORWARD: {
    status = create_tensor_descriptor(&node->x, &prepared->x);
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
    status = create_filter_descriptor(&node->w, &prepared->w);
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
    status = create_tensor_descriptor(&node->y, &prepared->y);
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
    status = create_convolution_descriptor(&node->convolution,
                                           &prepared->convolution);
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
    size_t workspace_size = 0;
    status = cudnnGetConvolutionForwardWorkspaceSize(
        handle, prepared->x, prepared->w, prepared->convolution,
        prepared->y, (cudnnConvolutionFwdAlgo_t)node->forward_algorithm,
        &workspace_size);
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
    return workspace_size == 0 && node->workspace_size == 0
               ? CUDNN_STATUS_SUCCESS : CUDNN_STATUS_NOT_SUPPORTED;
  }
  case NVK_CUDNN_GRAPH_CONVOLUTION_BACKWARD_DATA: {
    status = create_filter_descriptor(&node->w, &prepared->w);
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
    status = create_tensor_descriptor(&node->b, &prepared->b);
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
    status = create_tensor_descriptor(&node->dx, &prepared->dx);
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
    status = create_convolution_descriptor(&node->convolution,
                                           &prepared->convolution);
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
    size_t workspace_size = 0;
    status = cudnnGetConvolutionBackwardDataWorkspaceSize(
        handle, prepared->w, prepared->b, prepared->convolution,
        prepared->dx,
        (cudnnConvolutionBwdDataAlgo_t)node->backward_data_algorithm,
        &workspace_size);
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
    return workspace_size == 0 && node->workspace_size == 0
               ? CUDNN_STATUS_SUCCESS : CUDNN_STATUS_NOT_SUPPORTED;
  }
  case NVK_CUDNN_GRAPH_CONVOLUTION_BACKWARD_FILTER: {
    status = create_tensor_descriptor(&node->x, &prepared->x);
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
    status = create_tensor_descriptor(&node->b, &prepared->b);
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
    status = create_filter_descriptor(&node->dw, &prepared->dw);
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
    status = create_convolution_descriptor(&node->convolution,
                                           &prepared->convolution);
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
    size_t workspace_size = 0;
    status = cudnnGetConvolutionBackwardFilterWorkspaceSize(
        handle, prepared->x, prepared->b, prepared->convolution,
        prepared->dw,
        (cudnnConvolutionBwdFilterAlgo_t)node->backward_filter_algorithm,
        &workspace_size);
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
    return workspace_size == 0 && node->workspace_size == 0
               ? CUDNN_STATUS_SUCCESS : CUDNN_STATUS_NOT_SUPPORTED;
  }
  case NVK_CUDNN_GRAPH_POINTWISE:
    if (node->workspace_size != 0)
      return CUDNN_STATUS_NOT_SUPPORTED;
    {
      pointwise_arguments arguments;
      return make_pointwise_arguments(node, &arguments);
    }
  default:
    return CUDNN_STATUS_NOT_SUPPORTED;
  }
}

static void destroy_prepared_node(prepared_graph_node *prepared)
{
  if (prepared->x)
    (void)cudnnDestroyTensorDescriptor(prepared->x);
  if (prepared->b)
    (void)cudnnDestroyTensorDescriptor(prepared->b);
  if (prepared->y)
    (void)cudnnDestroyTensorDescriptor(prepared->y);
  if (prepared->dx)
    (void)cudnnDestroyTensorDescriptor(prepared->dx);
  if (prepared->w)
    (void)cudnnDestroyFilterDescriptor(prepared->w);
  if (prepared->dw)
    (void)cudnnDestroyFilterDescriptor(prepared->dw);
  if (prepared->convolution)
    (void)cudnnDestroyConvolutionDescriptor(prepared->convolution);
  memset(prepared, 0, sizeof(*prepared));
}

static cudnnStatus_t prepare_graph_modules(cudnnBackendDescriptor_t plan,
                                          const nvk_cudnn_graph_plan_view *view,
                                          cudnnHandle_t handle)
{
  for (size_t index = 0; index < view->node_count; ++index) {
    nvk_cudnn_graph_node_view node;
    cudnnStatus_t status = nvk_cudnn_plan_get_node(plan, index, &node);
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
    if (node.op_kind == NVK_CUDNN_GRAPH_CONVOLUTION_BACKWARD_DATA ||
        node.op_kind == NVK_CUDNN_GRAPH_CONVOLUTION_BACKWARD_FILTER) {
      extern cudnnStatus_t nvk_cudnn_prepare_backward(cudnnHandle_t);
      status = nvk_cudnn_prepare_backward(handle);
      if (status != CUDNN_STATUS_SUCCESS)
        return status;
    } else if (node.op_kind == NVK_CUDNN_GRAPH_POINTWISE) {
      status = nvk_cudnn_pointwise_prepare();
      if (status != CUDNN_STATUS_SUCCESS)
        return status;
    }
  }
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t execute_node(cudnnHandle_t handle,
                                  const nvk_cudnn_graph_node_view *node,
                                  const prepared_graph_node *prepared,
                                  const graph_tensor_binding *bindings,
                                  size_t binding_count,
                                  cudaStream_t stream)
{
  float alpha = node->alpha;
  float beta = node->beta;
  switch (node->op_kind) {
  case NVK_CUDNN_GRAPH_CONVOLUTION_FORWARD:
    return cudnnConvolutionForward(
        handle, &alpha, prepared->x, resolve_tensor(bindings, binding_count,
                                                     &node->x),
        prepared->w, resolve_tensor(bindings, binding_count, &node->w),
        prepared->convolution,
        (cudnnConvolutionFwdAlgo_t)node->forward_algorithm, NULL, 0, &beta,
        prepared->y, resolve_tensor(bindings, binding_count, &node->y));
  case NVK_CUDNN_GRAPH_CONVOLUTION_BACKWARD_DATA:
    return cudnnConvolutionBackwardData(
        handle, &alpha, prepared->w,
        resolve_tensor(bindings, binding_count, &node->w), prepared->b,
        resolve_tensor(bindings, binding_count, &node->b),
        prepared->convolution,
        (cudnnConvolutionBwdDataAlgo_t)node->backward_data_algorithm,
        NULL, 0, &beta, prepared->dx,
        resolve_tensor(bindings, binding_count, &node->dx));
  case NVK_CUDNN_GRAPH_CONVOLUTION_BACKWARD_FILTER:
    return cudnnConvolutionBackwardFilter(
        handle, &alpha, prepared->x,
        resolve_tensor(bindings, binding_count, &node->x), prepared->b,
        resolve_tensor(bindings, binding_count, &node->b),
        prepared->convolution,
        (cudnnConvolutionBwdFilterAlgo_t)node->backward_filter_algorithm,
        NULL, 0, &beta, prepared->dw,
        resolve_tensor(bindings, binding_count, &node->dw));
  case NVK_CUDNN_GRAPH_POINTWISE: {
    pointwise_arguments arguments;
    cudnnStatus_t status = make_pointwise_arguments(node, &arguments);
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
    return nvk_cudnn_pointwise_execute(
        (CUdeviceptr)(uintptr_t)resolve_tensor(bindings, binding_count,
                                                &node->x),
        (CUdeviceptr)(uintptr_t)resolve_tensor(bindings, binding_count,
                                                &node->b),
        (CUdeviceptr)(uintptr_t)resolve_tensor(bindings, binding_count,
                                                &node->y),
        arguments.output_dimensions, arguments.x_strides,
        arguments.b_strides, arguments.kind,
        node->alpha1, node->alpha2, node->relu_lower, node->relu_upper,
        node->relu_lower_slope, node->nan_propagation, stream);
  }
  default:
    return CUDNN_STATUS_NOT_SUPPORTED;
  }
}

static cudnnStatus_t nvk_cudnn_get_execution_plan_workspace_size_impl(
    cudnnHandle_t handle, cudnnBackendDescriptor_t execution_plan,
    cudnnBackendDescriptor_t variant_pack, size_t *workspace_size_out)
{
  if (!workspace_size_out)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  *workspace_size_out = 0;
  nvk_cudnn_graph_plan_view view;
  cudnnStatus_t status = nvk_cudnn_plan_get_view(execution_plan, &view);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = nvk_cudnn_plan_validate_handle(execution_plan, handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  cudaStream_t stream = NULL;
  status = cudnnGetStream(handle, &stream);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  graph_variant_pack pack;
  struct cudnnBackendDescriptorStruct *pack_entry = NULL;
  status = read_variant_pack(variant_pack, &pack, &pack_entry);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (pack_entry->context != view.context)
    return CUDNN_STATUS_BAD_PARAM_STREAM_MISMATCH;
  graph_tensor_binding *bindings = NULL;
  size_t binding_count = 0;
  status = collect_bindings(execution_plan, &view, &bindings,
                            &binding_count);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = validate_uid_coverage(bindings, binding_count, &pack);
  free(bindings);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  *workspace_size_out = view.workspace_size;
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetExecutionPlanWorkspaceSize(
    cudnnHandle_t handle, cudnnBackendDescriptor_t execution_plan,
    cudnnBackendDescriptor_t variant_pack, size_t *workspace_size_out)
{
  cudnnStatus_t status = nvk_cudnn_get_execution_plan_workspace_size_impl(
      handle, execution_plan, variant_pack, workspace_size_out);
  nvk_cudnn_error_record(status, "cudnnGetExecutionPlanWorkspaceSize", NULL);
  return status;
}

static cudnnStatus_t nvk_cudnn_backend_execute_impl(
    cudnnHandle_t handle, cudnnBackendDescriptor_t execution_plan,
    cudnnBackendDescriptor_t variant_pack)
{
  nvk_cudnn_graph_plan_view view;
  cudnnStatus_t status = nvk_cudnn_plan_get_view(execution_plan, &view);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = nvk_cudnn_plan_validate_handle(execution_plan, handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;

  cudaStream_t stream = NULL;
  status = cudnnGetStream(handle, &stream);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  CUcontext current_context = NULL;
  CUresult driver_result = cuCtxGetCurrent(&current_context);
  if (driver_result != CUDA_SUCCESS || current_context != view.context)
    return CUDNN_STATUS_BAD_PARAM_STREAM_MISMATCH;

  graph_variant_pack pack;
  struct cudnnBackendDescriptorStruct *pack_entry = NULL;
  status = read_variant_pack(variant_pack, &pack, &pack_entry);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (pack_entry->context != view.context)
    return CUDNN_STATUS_BAD_PARAM_STREAM_MISMATCH;

  graph_tensor_binding *bindings = NULL;
  size_t binding_count = 0;
  status = collect_bindings(execution_plan, &view, &bindings,
                            &binding_count);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = validate_uid_coverage(bindings, binding_count, &pack);
  if (status != CUDNN_STATUS_SUCCESS) {
    free(bindings);
    return status;
  }

  if (view.workspace_size != 0 &&
      (!pack.has_workspace || !pack.workspace)) {
    free(bindings);
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  }
  status = bind_and_validate_tensors(bindings, binding_count, &pack,
                                     pack.workspace, view.workspace_size,
                                     view.context);
  if (status != CUDNN_STATUS_SUCCESS) {
    free(bindings);
    return status;
  }

  if (view.node_count > SIZE_MAX / sizeof(prepared_graph_node)) {
    free(bindings);
    return CUDNN_STATUS_NOT_SUPPORTED;
  }
  prepared_graph_node *prepared = calloc(view.node_count, sizeof(*prepared));
  if (!prepared) {
    free(bindings);
    return CUDNN_STATUS_INTERNAL_ERROR_HOST_ALLOCATION_FAILED;
  }

  status = prepare_graph_modules(execution_plan, &view, handle);
  if (status != CUDNN_STATUS_SUCCESS)
    goto cleanup;
  for (size_t index = 0; index < view.node_count; ++index) {
    nvk_cudnn_graph_node_view node;
    status = nvk_cudnn_plan_get_node(execution_plan, index, &node);
    if (status != CUDNN_STATUS_SUCCESS)
      goto cleanup;
    status = prepare_node(handle, &node, &prepared[index]);
    if (status != CUDNN_STATUS_SUCCESS)
      goto cleanup;
  }

  for (size_t index = 0; index < view.node_count; ++index) {
    nvk_cudnn_graph_node_view node;
    status = nvk_cudnn_plan_get_node(execution_plan, index, &node);
    if (status != CUDNN_STATUS_SUCCESS)
      goto cleanup;
    status = execute_node(handle, &node, &prepared[index], bindings,
                          binding_count, stream);
    if (status != CUDNN_STATUS_SUCCESS)
      goto cleanup;
  }

cleanup:
  for (size_t index = 0; index < view.node_count; ++index)
    destroy_prepared_node(&prepared[index]);
  free(prepared);
  free(bindings);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnBackendExecute(
    cudnnHandle_t handle, cudnnBackendDescriptor_t execution_plan,
    cudnnBackendDescriptor_t variant_pack)
{
  cudnnStatus_t status = nvk_cudnn_backend_execute_impl(
      handle, execution_plan, variant_pack);
  nvk_cudnn_error_record(status, "cudnnBackendExecute", NULL);
  return status;
}
