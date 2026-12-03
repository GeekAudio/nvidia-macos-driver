#define _DARWIN_C_SOURCE 1
#include "cudnn_graph_plan.h"
#include "cudnn_backend_internal.h"
#include "cudnn_error_internal.h"
#include "cudnn_matmul_internal.h"
#include "cudnn_pointwise_internal.h"
#include "cudnn_pooling_internal.h"
#include "include/cublas_v2.h"

#include <limits.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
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
  bool is_by_value;
  float host_value;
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

typedef struct matmul_arguments {
  int m;
  int n;
  int k;
  int lda;
  int ldb;
  int ldc;
  int batch_rank;
  size_t batch_count;
  size_t batch_dimensions[2];
  size_t a_batch_strides[2];
  size_t b_batch_strides[2];
  size_t c_batch_strides[2];
  cublasOperation_t trans_a;
  cublasOperation_t trans_b;
  bool row_major_output;
} matmul_arguments;

typedef struct prepared_graph_node {
  cudnnTensorDescriptor_t x;
  cudnnTensorDescriptor_t b;
  cudnnTensorDescriptor_t y;
  cudnnTensorDescriptor_t dx;
  cudnnFilterDescriptor_t w;
  cudnnFilterDescriptor_t dw;
  cudnnConvolutionDescriptor_t convolution;
  matmul_arguments matmul;
  double epsilon, momentum;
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
  if (required_alignment == 0 ||
      (required_alignment & (required_alignment - 1u)) != 0 ||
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
        binding->is_by_value != tensor->is_by_value ||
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
  binding->is_by_value = tensor->is_by_value;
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
  if (view->node_count == 0 || view->node_count > SIZE_MAX / NVK_CUDNN_GRAPH_TENSOR_ROLES ||
      view->node_count * NVK_CUDNN_GRAPH_TENSOR_ROLES > SIZE_MAX / sizeof(graph_tensor_binding))
    return CUDNN_STATUS_NOT_SUPPORTED;
  size_t capacity = view->node_count * NVK_CUDNN_GRAPH_TENSOR_ROLES;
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
    for (size_t role = 0; role < NVK_CUDNN_GRAPH_TENSOR_ROLES; ++role) {
      status = append_tensor(bindings, &count, capacity,
                             nvk_cudnn_graph_tensor_at(&node, role));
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

    if (binding->is_by_value) {
      mach_vm_size_t copied = 0;
      kern_return_t result = mach_vm_read_overwrite(
          mach_task_self(), (mach_vm_address_t)(uintptr_t)binding->data,
          sizeof(binding->host_value), (mach_vm_address_t)(uintptr_t)&binding->host_value,
          &copied);
      if (result != KERN_SUCCESS || copied != sizeof(binding->host_value))
        return CUDNN_STATUS_BAD_PARAM;
      continue;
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
      if (bindings[left].is_by_value || bindings[right].is_by_value ||
          bindings[left].uid == bindings[right].uid)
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

static float resolve_host_scalar(const graph_tensor_binding *bindings,
                                 size_t count, const nvk_cudnn_tensor_view *tensor)
{
  for (size_t i = 0; i < count; ++i)
    if (bindings[i].is_by_value && bindings[i].uid == tensor->uid)
      return bindings[i].host_value;
  return NAN;
}

static bool int_value(int64_t value, int *result)
{
  if (value < INT_MIN || value > INT_MAX)
    return false;
  *result = (int)value;
  return true;
}

static bool multiply_size(size_t left, size_t right, size_t *product)
{
  if (left != 0 && right > SIZE_MAX / left)
    return false;
  *product = left * right;
  return true;
}

static bool tensor_element_stride(const nvk_cudnn_tensor_view *tensor,
                                  int axis, size_t *stride)
{
  if (!tensor || axis < 0 || axis >= tensor->rank ||
      tensor->strides[axis] < 0 ||
      (uint64_t)tensor->strides[axis] > SIZE_MAX)
    return false;
  *stride = (size_t)tensor->strides[axis];
  return true;
}

static bool matrix_layout(const nvk_cudnn_tensor_view *tensor, int rows,
                          int columns, cublasOperation_t *transpose,
                          int *leading_dimension, bool *column_major)
{
  if (!tensor || tensor->rank < 2 || rows <= 0 || columns <= 0 ||
      !transpose || !leading_dimension || !column_major)
    return false;
  size_t row_stride = 0, column_stride = 0;
  if (!tensor_element_stride(tensor, tensor->rank - 2, &row_stride) ||
      !tensor_element_stride(tensor, tensor->rank - 1, &column_stride))
    return false;
  if (row_stride == 1 && column_stride >= (size_t)rows) {
    if (column_stride > INT_MAX)
      return false;
    *transpose = CUBLAS_OP_N;
    *leading_dimension = (int)column_stride;
    *column_major = true;
    return true;
  }
  if (column_stride == 1 && row_stride >= (size_t)columns) {
    if (row_stride > INT_MAX)
      return false;
    *transpose = CUBLAS_OP_T;
    *leading_dimension = (int)row_stride;
    *column_major = false;
    return true;
  }
  return false;
}

static bool matrix_element_span(int rows, int columns, int64_t row_stride,
                                int64_t column_stride, size_t *span)
{
  if (rows <= 0 || columns <= 0 || row_stride < 0 || column_stride < 0 ||
      (uint64_t)row_stride > SIZE_MAX ||
      (uint64_t)column_stride > SIZE_MAX)
    return false;
  size_t row_offset = 0, column_offset = 0;
  if (!multiply_size((size_t)(rows - 1), (size_t)row_stride, &row_offset) ||
      !multiply_size((size_t)(columns - 1), (size_t)column_stride,
                     &column_offset) ||
      !add_size(row_offset, column_offset, span) ||
      !add_size(*span, 1u, span))
    return false;
  return true;
}

static bool validate_matmul_tensor_span(
    const nvk_cudnn_tensor_view *tensor, int batch_rank,
    const size_t batch_dimensions[2], const size_t batch_strides[2],
    size_t matrix_span)
{
  size_t maximum_offset = matrix_span - 1u;
  for (int axis = 0; axis < batch_rank; ++axis) {
    size_t extent = 0;
    if (!multiply_size(batch_dimensions[axis] - 1u, batch_strides[axis],
                       &extent) ||
        !add_size(maximum_offset, extent, &maximum_offset))
      return false;
  }
  if (maximum_offset == SIZE_MAX ||
      maximum_offset + 1u > tensor->storage_bytes / sizeof(float))
    return false;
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
      (node->x.rank != 3 && node->x.rank != 4) ||
      node->x.rank != node->y.rank ||
      node->x.data_type != CUDNN_DATA_FLOAT ||
      node->y.data_type != CUDNN_DATA_FLOAT)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  int rank = node->y.rank;
  int axis_offset = 4 - rank;
  memset(arguments, 0, sizeof(*arguments));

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
  for (int logical_axis = rank - 1; logical_axis >= 0; --logical_axis) {
    if (node->y.dimensions[logical_axis] <= 0 ||
        node->y.dimensions[logical_axis] > INT32_MAX ||
        node->y.strides[logical_axis] != expected_stride)
      return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    if (expected_stride > INT64_MAX / node->y.dimensions[logical_axis])
      return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    expected_stride *= node->y.dimensions[logical_axis];
  }

  for (int axis = 0; axis < 4; ++axis) {
    if (axis < axis_offset) {
      arguments->output_dimensions[axis] = 1;
      arguments->x_strides[axis] = 0;
      arguments->b_strides[axis] = 0;
      continue;
    }
    int logical_axis = axis - axis_offset;
    int64_t y_dimension = node->y.dimensions[logical_axis];
    int64_t x_dimension = node->x.dimensions[logical_axis];
    int64_t x_stride = node->x.strides[logical_axis];
    if (x_dimension <= 0 || x_dimension > y_dimension ||
        (x_dimension != y_dimension && x_dimension != 1) ||
        x_stride < 0 || x_stride > INT32_MAX)
      return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    arguments->output_dimensions[axis] = (int32_t)y_dimension;
    arguments->x_strides[axis] =
        (int32_t)((x_dimension == 1 && y_dimension != 1) ? 0 : x_stride);

    if (node->b.present) {
      int64_t b_dimension = node->b.dimensions[logical_axis];
      int64_t b_stride = node->b.strides[logical_axis];
      if (node->b.rank != rank ||
          node->b.data_type != CUDNN_DATA_FLOAT ||
          b_dimension <= 0 || b_dimension > y_dimension ||
          (b_dimension != y_dimension && b_dimension != 1) ||
          b_stride < 0 || b_stride > INT32_MAX)
        return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
      arguments->b_strides[axis] =
          (int32_t)((b_dimension == 1 && y_dimension != 1) ? 0 : b_stride);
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

static cudnnStatus_t make_matmul_arguments(
    const nvk_cudnn_graph_node_view *node, matmul_arguments *arguments)
{
  if (!node || !arguments || !node->x.present || !node->w.present ||
      !node->y.present || node->x.rank < 2 || node->x.rank > 4 ||
      node->w.rank != node->x.rank || node->y.rank != node->x.rank ||
      node->x.data_type != CUDNN_DATA_FLOAT ||
      node->w.data_type != CUDNN_DATA_FLOAT ||
      node->y.data_type != CUDNN_DATA_FLOAT ||
      node->matmul.compute_type != CUDNN_DATA_FLOAT ||
      node->workspace_size != 0)
    return CUDNN_STATUS_NOT_SUPPORTED;

  memset(arguments, 0, sizeof(*arguments));
  int rank = node->x.rank;
  int batch_rank = rank - 2;
  int m = 0, n = 0, k = 0;
  if (!int_value(node->matmul.m, &m) ||
      !int_value(node->matmul.n, &n) ||
      !int_value(node->matmul.k, &k) || m <= 0 || n <= 0 || k <= 0 ||
      batch_rank != node->matmul.batch_rank || batch_rank < 0 ||
      batch_rank > 2 ||
      node->x.dimensions[rank - 2] != m ||
      node->x.dimensions[rank - 1] != k ||
      node->w.dimensions[rank - 2] != k ||
      node->w.dimensions[rank - 1] != n ||
      node->y.dimensions[rank - 2] != m ||
      node->y.dimensions[rank - 1] != n)
    return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;

  arguments->m = m;
  arguments->n = n;
  arguments->k = k;
  arguments->batch_rank = batch_rank;
  arguments->batch_count = 1;
  for (int axis = 0; axis < batch_rank; ++axis) {
    int64_t a_dimension = node->x.dimensions[axis];
    int64_t b_dimension = node->w.dimensions[axis];
    int64_t c_dimension = node->y.dimensions[axis];
    if (a_dimension <= 0 || b_dimension <= 0 || c_dimension <= 0 ||
        (a_dimension != b_dimension && a_dimension != 1 && b_dimension != 1) ||
        c_dimension != (a_dimension > b_dimension ? a_dimension : b_dimension) ||
        node->matmul.batch_dimensions[axis] != c_dimension)
      return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    arguments->batch_dimensions[axis] = (size_t)c_dimension;
    if (!multiply_size(arguments->batch_count,
                       arguments->batch_dimensions[axis],
                       &arguments->batch_count))
      return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;

    size_t a_stride = 0, b_stride = 0, c_stride = 0;
    if (!tensor_element_stride(&node->x, axis, &a_stride) ||
        !tensor_element_stride(&node->w, axis, &b_stride) ||
        !tensor_element_stride(&node->y, axis, &c_stride))
      return CUDNN_STATUS_NOT_SUPPORTED_LAYOUT;
    if (a_dimension == 1 && c_dimension > 1)
      a_stride = 0;
    if (b_dimension == 1 && c_dimension > 1)
      b_stride = 0;
    arguments->a_batch_strides[axis] = a_stride;
    arguments->b_batch_strides[axis] = b_stride;
    arguments->c_batch_strides[axis] = c_stride;
  }
  if (arguments->batch_count > INT64_MAX ||
      node->matmul.batch_count != (int64_t)arguments->batch_count)
    return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;

  bool a_column_major = false, b_column_major = false;
  bool c_column_major = false;
  int lda = 0, ldb = 0, ldc = 0;
  size_t a_matrix_span = 0, b_matrix_span = 0, c_matrix_span = 0;
  cublasOperation_t unused_output_transpose = CUBLAS_OP_N;
  if (!matrix_layout(&node->x, m, k, &arguments->trans_a, &lda,
                     &a_column_major) ||
      !matrix_layout(&node->w, k, n, &arguments->trans_b, &ldb,
                     &b_column_major) ||
      !matrix_layout(&node->y, m, n, &unused_output_transpose, &ldc,
                     &c_column_major) ||
      !matrix_element_span(m, k, node->x.strides[rank - 2],
                           node->x.strides[rank - 1], &a_matrix_span) ||
      !matrix_element_span(k, n, node->w.strides[rank - 2],
                           node->w.strides[rank - 1], &b_matrix_span) ||
      !matrix_element_span(m, n, node->y.strides[rank - 2],
                           node->y.strides[rank - 1], &c_matrix_span))
    return CUDNN_STATUS_NOT_SUPPORTED_LAYOUT;

  arguments->lda = lda;
  arguments->ldb = ldb;
  arguments->ldc = ldc;
  arguments->row_major_output = !c_column_major;
  int launch_m = arguments->row_major_output ? n : m;
  int launch_n = arguments->row_major_output ? m : n;
  CUdevice device = 0;
  int max_grid_x = 0, max_grid_y = 0;
  CUresult driver_result = cuDeviceGet(&device, 0);
  if (driver_result == CUDA_SUCCESS)
    driver_result = cuDeviceGetAttribute(
        &max_grid_x, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, device);
  if (driver_result == CUDA_SUCCESS)
    driver_result = cuDeviceGetAttribute(
        &max_grid_y, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y, device);
  if (driver_result != CUDA_SUCCESS)
    return CUDNN_STATUS_EXECUTION_FAILED_CUDA_DRIVER;
  if (max_grid_x <= 0 || max_grid_y <= 0 ||
      ((uint64_t)launch_m + 15u) / 16u > (uint64_t)max_grid_x ||
      ((uint64_t)launch_n + 15u) / 16u > (uint64_t)max_grid_y)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;

  if (!validate_matmul_tensor_span(&node->x, batch_rank,
                                   arguments->batch_dimensions,
                                   arguments->a_batch_strides,
                                   a_matrix_span) ||
      !validate_matmul_tensor_span(&node->w, batch_rank,
                                   arguments->batch_dimensions,
                                   arguments->b_batch_strides,
                                   b_matrix_span) ||
      !validate_matmul_tensor_span(&node->y, batch_rank,
                                   arguments->batch_dimensions,
                                   arguments->c_batch_strides,
                                   c_matrix_span))
    return CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND;
  /* The finalized plan has already proved the output's full element-stride
   * layout non-overlapping. Do not impose a second bounding-envelope test
   * here: interleaved batches can have overlapping envelopes while their
   * actual matrix elements remain disjoint. */
  (void)a_column_major;
  (void)b_column_major;
  return CUDNN_STATUS_SUCCESS;
}

static bool matmul_batch_offset(size_t batch_index,
                                const matmul_arguments *arguments,
                                const size_t batch_strides[2],
                                size_t *offset)
{
  size_t result = 0;
  for (int axis = arguments->batch_rank - 1; axis >= 0; --axis) {
    size_t dimension = arguments->batch_dimensions[axis];
    size_t coordinate = batch_index % dimension;
    batch_index /= dimension;
    size_t contribution = 0;
    if (!multiply_size(coordinate, batch_strides[axis], &contribution) ||
        !add_size(result, contribution, &result))
      return false;
  }
  *offset = result;
  return true;
}

static bool pointer_with_element_offset(void *base, size_t offset,
                                        CUdeviceptr *pointer)
{
  size_t byte_offset = 0;
  uintptr_t base_address = (uintptr_t)base;
  if (!multiply_size(offset, sizeof(float), &byte_offset) ||
      byte_offset > UINTPTR_MAX - base_address)
    return false;
  *pointer = (CUdeviceptr)(base_address + byte_offset);
  return true;
}

static cublasOperation_t transpose_opposite(cublasOperation_t operation)
{
  return operation == CUBLAS_OP_N ? CUBLAS_OP_T : CUBLAS_OP_N;
}

static cudnnStatus_t execute_matmul(
    cublasHandle_t blas, const nvk_cudnn_graph_node_view *node,
    const matmul_arguments *arguments, const graph_tensor_binding *bindings,
    size_t binding_count)
{
  if (!blas || !node || !arguments)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  void *a_base = resolve_tensor(bindings, binding_count, &node->x);
  void *b_base = resolve_tensor(bindings, binding_count, &node->w);
  void *c_base = resolve_tensor(bindings, binding_count, &node->y);
  if (!a_base || !b_base || !c_base)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;

  float alpha = 1.0f;
  float beta = 0.0f;
  for (size_t batch = 0; batch < arguments->batch_count; ++batch) {
    size_t a_offset = 0, b_offset = 0, c_offset = 0;
    CUdeviceptr a_pointer = 0, b_pointer = 0, c_pointer = 0;
    if (!matmul_batch_offset(batch, arguments,
                             arguments->a_batch_strides, &a_offset) ||
        !matmul_batch_offset(batch, arguments,
                             arguments->b_batch_strides, &b_offset) ||
        !matmul_batch_offset(batch, arguments,
                             arguments->c_batch_strides, &c_offset) ||
        !pointer_with_element_offset(a_base, a_offset, &a_pointer) ||
        !pointer_with_element_offset(b_base, b_offset, &b_pointer) ||
        !pointer_with_element_offset(c_base, c_offset, &c_pointer))
      return CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND;

    cublasStatus_t blas_status;
    if (arguments->row_major_output) {
      blas_status = cublasSgemm_v2(
          blas, transpose_opposite(arguments->trans_b),
          transpose_opposite(arguments->trans_a), arguments->n,
          arguments->m, arguments->k, &alpha,
          (const float *)(uintptr_t)b_pointer, arguments->ldb,
          (const float *)(uintptr_t)a_pointer, arguments->lda, &beta,
          (float *)(uintptr_t)c_pointer, arguments->ldc);
    } else {
      blas_status = cublasSgemm_v2(
          blas, arguments->trans_a, arguments->trans_b, arguments->m,
          arguments->n, arguments->k, &alpha,
          (const float *)(uintptr_t)a_pointer, arguments->lda,
          (const float *)(uintptr_t)b_pointer, arguments->ldb, &beta,
          (float *)(uintptr_t)c_pointer, arguments->ldc);
    }
    if (blas_status != CUBLAS_STATUS_SUCCESS)
      return nvk_cudnn_from_blas_status(blas_status);
  }
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t create_tensor_descriptor(
    const nvk_cudnn_tensor_view *view,
    cudnnTensorDescriptor_t *descriptor)
{
  if (!view->present || view->rank != 4 ||
      !nvk_cudnn_float_storage_bytes(view->data_type))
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
      *descriptor, view->data_type, dimensions[0], dimensions[1],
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
      !nvk_cudnn_float_storage_bytes(view->data_type))
    return CUDNN_STATUS_NOT_SUPPORTED;
  cudnnTensorFormat_t format;
  if (!nvk_cudnn_convolution_filter_format(view, &format))
    return CUDNN_STATUS_NOT_SUPPORTED_LAYOUT;
  int dimensions[4];
  for (int axis = 0; axis < 4; ++axis) {
    if (!int_value(view->dimensions[axis], &dimensions[axis]) ||
        dimensions[axis] <= 0)
      return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  }
  cudnnStatus_t status = cudnnCreateFilterDescriptor(descriptor);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = cudnnSetFilter4dDescriptor(*descriptor, view->data_type,
                                      format, dimensions[0],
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
    if (workspace_size != 0 || node->workspace_size != 0)
      return CUDNN_STATUS_NOT_SUPPORTED;
    return nvk_cudnn_prepare_convolution(handle, prepared->x, prepared->w,
                                         prepared->y, false);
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
    if (workspace_size != 0 || node->workspace_size != 0)
      return CUDNN_STATUS_NOT_SUPPORTED;
    return nvk_cudnn_prepare_convolution(handle, prepared->dx, prepared->w,
                                         prepared->b, true);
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
    if (workspace_size != 0 || node->workspace_size != 0)
      return CUDNN_STATUS_NOT_SUPPORTED;
    return nvk_cudnn_prepare_convolution(handle, prepared->x, prepared->dw,
                                         prepared->b, true);
  }
  case NVK_CUDNN_GRAPH_POINTWISE:
    if (node->workspace_size != 0)
      return CUDNN_STATUS_NOT_SUPPORTED;
    {
      pointwise_arguments arguments;
      return make_pointwise_arguments(node, &arguments);
    }
  case NVK_CUDNN_GRAPH_RESAMPLE_FORWARD:
  case NVK_CUDNN_GRAPH_RESAMPLE_BACKWARD:
  case NVK_CUDNN_GRAPH_BATCHNORM_INFERENCE:
  case NVK_CUDNN_GRAPH_BATCHNORM_TRAINING:
  case NVK_CUDNN_GRAPH_BATCHNORM_BACKWARD:
    return CUDNN_STATUS_SUCCESS; // All tensor geometry was checked at plan creation.
  case NVK_CUDNN_GRAPH_MATMUL:
    return make_matmul_arguments(node, &prepared->matmul);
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
                                          cudnnHandle_t handle,
                                          cublasHandle_t *blas_out)
{
  bool needs_blas = false;
  for (size_t index = 0; index < view->node_count; ++index) {
    nvk_cudnn_graph_node_view node;
    cudnnStatus_t status = nvk_cudnn_plan_get_node(plan, index, &node);
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
    if (node.op_kind == NVK_CUDNN_GRAPH_POINTWISE) {
      status = nvk_cudnn_pointwise_prepare();
      if (status != CUDNN_STATUS_SUCCESS)
        return status;
    }
    if (node.op_kind == NVK_CUDNN_GRAPH_BATCHNORM_INFERENCE) {
      status = nvk_cudnn_graph_batchnorm_prepare(handle);
      if (status != CUDNN_STATUS_SUCCESS)
        return status;
    }
    if (node.op_kind == NVK_CUDNN_GRAPH_BATCHNORM_TRAINING ||
        node.op_kind == NVK_CUDNN_GRAPH_BATCHNORM_BACKWARD) {
      status = nvk_cudnn_batchnorm_training_prepare(handle);
      if (status != CUDNN_STATUS_SUCCESS)
        return status;
    }
    if (node.op_kind == NVK_CUDNN_GRAPH_RESAMPLE_FORWARD ||
        node.op_kind == NVK_CUDNN_GRAPH_RESAMPLE_BACKWARD) {
      cudnnDataType_t type = node.op_kind == NVK_CUDNN_GRAPH_RESAMPLE_FORWARD
          ? node.x.data_type : node.dx.data_type;
      status = nvk_cudnn_graph_resample_prepare(handle, type, node.resample.spatial_rank == 3);
      if (status != CUDNN_STATUS_SUCCESS)
        return status;
    }
    if (node.op_kind == NVK_CUDNN_GRAPH_MATMUL)
      needs_blas = true;
  }
  if (needs_blas)
    return nvk_cudnn_prepare_matmul(handle, blas_out);
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t execute_batchnorm_inference(
    cudnnHandle_t handle, const nvk_cudnn_graph_node_view *node,
    const graph_tensor_binding *bindings, size_t binding_count)
{
  nvk_cudnn_bn_graph_params params = {
      .x = (uintptr_t)resolve_tensor(bindings, binding_count, &node->x),
      .y = (uintptr_t)resolve_tensor(bindings, binding_count, &node->y),
      .scale = (uintptr_t)resolve_tensor(bindings, binding_count, &node->b),
      .bias = (uintptr_t)resolve_tensor(bindings, binding_count, &node->w),
      .mean = (uintptr_t)resolve_tensor(bindings, binding_count, &node->dx),
      .inverse_stddev = (uintptr_t)resolve_tensor(bindings, binding_count, &node->dw),
      .scale_stride = (uint32_t)node->b.strides[1],
      .bias_stride = (uint32_t)node->w.strides[1],
      .mean_stride = (uint32_t)node->dx.strides[1],
      .inverse_stride = (uint32_t)node->dw.strides[1],
      .element_count = 1};
  for (int axis = 0; axis < 5; ++axis) {
    params.dimensions[axis] = axis < node->x.rank ? (uint32_t)node->x.dimensions[axis] : 1;
    if (axis < node->x.rank) {
      params.x_stride[axis] = (uint32_t)node->x.strides[axis];
      params.y_stride[axis] = (uint32_t)node->y.strides[axis];
    }
    params.element_count *= params.dimensions[axis];
  }
  return nvk_cudnn_graph_batchnorm_launch(handle, &params);
}

static cudnnStatus_t execute_batchnorm_training(
    cudnnHandle_t handle, const nvk_cudnn_graph_node_view *node,
    const prepared_graph_node *prepared, const graph_tensor_binding *bindings,
    size_t binding_count)
{
  nvk_cudnn_bn_training_params p = {
      .epsilon = prepared->epsilon, .average_factor = prepared->momentum,
      .alpha_data = 1.0f, .alpha_parameter = 1.0f, .spatial = 1,
      .backward = node->op_kind == NVK_CUDNN_GRAPH_BATCHNORM_BACKWARD};
  p.x = (uintptr_t)resolve_tensor(bindings, binding_count, &node->x);
  p.output = (uintptr_t)resolve_tensor(bindings, binding_count, &node->y);
  p.scale = (uintptr_t)resolve_tensor(bindings, binding_count, &node->b);
  p.bias_or_dscale = (uintptr_t)resolve_tensor(bindings, binding_count,
      p.backward ? &node->normalization_dscale : &node->w);
  p.saved_mean = (uintptr_t)resolve_tensor(bindings, binding_count, &node->dx);
  p.saved_inverse = (uintptr_t)resolve_tensor(bindings, binding_count, &node->dw);
  p.previous_mean = (uintptr_t)resolve_tensor(bindings, binding_count, &node->previous_mean);
  p.previous_variance = (uintptr_t)resolve_tensor(bindings, binding_count, &node->previous_variance);
  p.running_mean = (uintptr_t)resolve_tensor(bindings, binding_count, &node->running_mean);
  p.running_variance = (uintptr_t)resolve_tensor(bindings, binding_count, &node->running_variance);
  const nvk_cudnn_tensor_view *channel_parameters[BN_CHANNEL_STRIDE_COUNT] = {
      [BN_SCALE_STRIDE] = &node->b, [BN_BIAS_STRIDE] = &node->w,
      [BN_SAVED_MEAN_STRIDE] = &node->dx, [BN_SAVED_INVERSE_STRIDE] = &node->dw,
      [BN_PREVIOUS_MEAN_STRIDE] = &node->previous_mean,
      [BN_PREVIOUS_VARIANCE_STRIDE] = &node->previous_variance,
      [BN_RUNNING_MEAN_STRIDE] = &node->running_mean,
      [BN_RUNNING_VARIANCE_STRIDE] = &node->running_variance};
  for (size_t i = 0; i < BN_CHANNEL_STRIDE_COUNT; ++i)
    p.channel_stride[i] = (uint32_t)channel_parameters[i]->strides[1];
  if (p.backward) {
    p.dy = (uintptr_t)resolve_tensor(bindings, binding_count, &node->normalization_dy);
    p.dbias = (uintptr_t)resolve_tensor(bindings, binding_count, &node->normalization_dbias);
    p.channel_stride[BN_DSCALE_STRIDE] = (uint32_t)node->normalization_dscale.strides[1];
    p.channel_stride[BN_DBIAS_STRIDE] = (uint32_t)node->normalization_dbias.strides[1];
  }
  for (int axis = 0; axis < 5; ++axis)
    p.dimensions[axis] = 1;
  for (int axis = 0; axis < node->x.rank; ++axis) {
    p.dimensions[axis] = (uint32_t)node->x.dimensions[axis];
    p.x_stride[axis] = (uint32_t)node->x.strides[axis];
    p.output_stride[axis] = (uint32_t)node->y.strides[axis];
    p.dy_stride[axis] = (uint32_t)node->normalization_dy.strides[axis];
  }
  return nvk_cudnn_batchnorm_training_launch(handle, &p);
}

static cudnnStatus_t execute_resample(cudnnHandle_t handle,
                                      const nvk_cudnn_graph_node_view *node,
                                      const graph_tensor_binding *bindings,
                                      size_t binding_count)
{
  const bool backwards = node->op_kind == NVK_CUDNN_GRAPH_RESAMPLE_BACKWARD;
  const nvk_cudnn_tensor_view *input = backwards ? &node->dx : &node->x;
  const nvk_cudnn_tensor_view *output = backwards ? &node->b : &node->y;
  const int h = input->rank - 2;
  const int w = h + 1;
  nvk_cudnn_resample_params params = {
      .pooling = {
          .x = (uintptr_t)resolve_tensor(bindings, binding_count, &node->x),
          .y = (uintptr_t)resolve_tensor(bindings, binding_count, &node->y),
          .dy = (uintptr_t)resolve_tensor(bindings, binding_count, &node->b),
          .dx = (uintptr_t)resolve_tensor(bindings, binding_count, &node->dx),
          .n = (uint32_t)input->dimensions[0],
          .c = (uint32_t)input->dimensions[1],
          .x_h = (uint32_t)input->dimensions[h],
          .x_w = (uint32_t)input->dimensions[w],
          .y_h = (uint32_t)output->dimensions[h],
          .y_w = (uint32_t)output->dimensions[w],
          .window_h = node->resample.window[1],
          .window_w = node->resample.window[2],
          .pad_h = node->resample.pre_padding[1],
          .pad_w = node->resample.pre_padding[2],
          .stride_h = node->resample.stride[1],
          .stride_w = node->resample.stride[2],
          .mode = (uint32_t)node->resample.mode,
          .direction = backwards ? NVK_CUDNN_POOLING_BACKWARD : NVK_CUDNN_POOLING_FORWARD,
          .nan_propagation = node->nan_propagation == CUDNN_PROPAGATE_NAN,
          .alpha = node->alpha, .beta = node->beta},
      .indices = (uintptr_t)resolve_tensor(bindings, binding_count, &node->resample_index),
      .index_width = (uint32_t)nvk_cudnn_index_width(node->resample_index.data_type)};
  const int axes[] = {0, 1, h, w};
  for (int i = 0; i < 4; ++i) {
    const int axis = axes[i];
    params.pooling.x_strides[i] = (uint32_t)node->x.strides[axis];
    params.pooling.y_strides[i] = (uint32_t)node->y.strides[axis];
    params.pooling.dy_strides[i] = (uint32_t)node->b.strides[axis];
    params.pooling.dx_strides[i] = (uint32_t)node->dx.strides[axis];
    params.index_strides[i] = (uint32_t)node->resample_index.strides[axis];
  }
  const nvk_cudnn_tensor_view *destination = backwards ? input : output;
  uint64_t count = 1;
  for (int axis = 0; axis < destination->rank; ++axis)
    count *= (uint64_t)destination->dimensions[axis];

  const nvk_cudnn_pooling_depth depth = {
      .input = (uint32_t)input->dimensions[2],
      .output = (uint32_t)output->dimensions[2],
      .x_stride = (uint32_t)node->x.strides[2],
      .y_stride = (uint32_t)node->y.strides[2],
      .dy_stride = (uint32_t)node->b.strides[2],
      .dx_stride = (uint32_t)node->dx.strides[2],
      .index_stride = (uint32_t)node->resample_index.strides[2],
      .window = node->resample.window[0],
      .pad = node->resample.pre_padding[0],
      .stride = node->resample.stride[0]};
  return nvk_cudnn_graph_resample_launch(handle, &params, input->data_type, count,
                                         input->rank == 5 ? &depth : NULL);
}

static cudnnStatus_t execute_node(cudnnHandle_t handle,
                                  const nvk_cudnn_graph_node_view *node,
                                  const prepared_graph_node *prepared,
                                  const graph_tensor_binding *bindings,
                                  size_t binding_count,
                                  cudaStream_t stream,
                                  cublasHandle_t blas)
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
  case NVK_CUDNN_GRAPH_RESAMPLE_FORWARD:
  case NVK_CUDNN_GRAPH_RESAMPLE_BACKWARD:
    return execute_resample(handle, node, bindings, binding_count);
  case NVK_CUDNN_GRAPH_BATCHNORM_INFERENCE:
    return execute_batchnorm_inference(handle, node, bindings, binding_count);
  case NVK_CUDNN_GRAPH_BATCHNORM_TRAINING:
  case NVK_CUDNN_GRAPH_BATCHNORM_BACKWARD:
    return execute_batchnorm_training(handle, node, prepared, bindings, binding_count);
  case NVK_CUDNN_GRAPH_MATMUL:
    return execute_matmul(blas, node, &prepared->matmul, bindings,
                          binding_count);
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

  cublasHandle_t blas = NULL;
  status = prepare_graph_modules(execution_plan, &view, handle, &blas);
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
    if (node.epsilon.present) {
      float epsilon = resolve_host_scalar(bindings, binding_count, &node.epsilon);
      float momentum = node.momentum.present
          ? resolve_host_scalar(bindings, binding_count, &node.momentum) : 0.0f;
      if (!(epsilon >= 0.0f) || !isfinite(epsilon) ||
          !(momentum >= 0.0f && momentum <= 1.0f)) {
        status = CUDNN_STATUS_BAD_PARAM;
        goto cleanup;
      }
      prepared[index].epsilon = epsilon;
      prepared[index].momentum = momentum;
    }
  }

  for (size_t index = 0; index < view.node_count; ++index) {
    nvk_cudnn_graph_node_view node;
    status = nvk_cudnn_plan_get_node(execution_plan, index, &node);
    if (status != CUDNN_STATUS_SUCCESS)
      goto cleanup;
    status = execute_node(handle, &node, &prepared[index], bindings,
                          binding_count, stream, blas);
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
