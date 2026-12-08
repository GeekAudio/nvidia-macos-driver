#define _DARWIN_C_SOURCE 1
#include "cudnn_graph_plan.h"
#include "cudnn_api_lock.h"
#include "cudnn_backend_internal.h"
#include "cudnn_error_internal.h"
#include "cuda_graph_internal.h"
#include "cudnn_matmul_internal.h"
#include "cudnn_pointwise_internal.h"
#include "cudnn_pooling_internal.h"
#include "cudnn_reduce_internal.h"
#include "kernels/cublaslt/gemm_type_codes.h"
#include "include/cublas_v2.h"

#include <limits.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct graph_variant_pack {
  nvk_cudnn_shape_overrides overrides;
  const int64_t *uids;
  void *const *data_pointers;
  int64_t count;
  void *workspace;
  bool has_bindings;
  bool has_workspace;
} graph_variant_pack;

typedef struct graph_tensor_binding {
  int64_t uid;
  bool is_virtual;
  bool is_by_value;
  uint32_t host_bits;
  size_t storage_bytes;
  size_t workspace_offset;
  size_t byte_alignment;
  void *data;
  CUdeviceptr allocation_base;
  size_t allocation_size;
} graph_tensor_binding;

typedef struct pointwise_arguments {
  union {
    nvk_cudnn_pointwise_params params;
    nvk_cudnn_pointwise_predicate_params predicate_params;
  };
  bool predicate;
  bool strided;
  bool host_value;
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
  cudaDataType_t a_type;
  cudaDataType_t b_type;
  cudaDataType_t c_type;
  size_t a_element_bytes;
  size_t b_element_bytes;
  size_t c_element_bytes;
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
  nvk_cudnn_pointwise_kernel kernel;
  union {
    pointwise_arguments pointwise;
    nvk_cudnn_rng_bernoulli_params rng;
  };
  matmul_arguments matmul;
  union {
    nvk_cudnn_sdpa_forward_sink_params sdpa_forward;
    nvk_cudnn_sdpa_backward_sink_params sdpa_backward;
  };
  nvk_cudnn_norm_forward_params norm_forward;
  nvk_cudnn_norm_backward_params norm_backward;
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
  status = nvk_cudnn_backend_get_shape_overrides(descriptor, &pack->overrides);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;

  const void *uids = NULL;
  const void *pointers = NULL;
  int64_t uid_count = 0;
  int64_t pointer_count = 0;
  cudnnStatus_t uid_status = get_attribute(
      descriptor, CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64,
      &uids, &uid_count);
  cudnnStatus_t pointer_status = get_attribute(
      descriptor, CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR,
      &pointers, &pointer_count);
  if (uid_status == CUDNN_STATUS_SUCCESS && pointer_status == CUDNN_STATUS_SUCCESS) {
    if (uid_count < 0 || pointer_count != uid_count ||
        (uid_count != 0 && (!uids || !pointers)))
      return CUDNN_STATUS_BAD_PARAM;
    pack->uids = uids;
    pack->data_pointers = pointers;
    pack->count = uid_count;
    pack->has_bindings = true;
  } else if (uid_status != CUDNN_STATUS_NOT_SUPPORTED ||
             pointer_status != CUDNN_STATUS_NOT_SUPPORTED) {
    return uid_status != CUDNN_STATUS_SUCCESS ? uid_status : pointer_status;
  }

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

  for (int64_t index = 0; index < pack->count; ++index) {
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

static cudnnStatus_t collect_bindings(const nvk_cudnn_graph_plan_view *view,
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
    nvk_cudnn_graph_node_view node = view->nodes[index];
    for (size_t role = 0; role < NVK_CUDNN_GRAPH_TENSOR_ROLES; ++role) {
      cudnnStatus_t status = append_tensor(
          bindings, &count, capacity, nvk_cudnn_graph_tensor_at(&node, role));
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
          sizeof(binding->host_bits), (mach_vm_address_t)(uintptr_t)&binding->host_bits,
          &copied);
      if (result != KERN_SUCCESS || copied != sizeof(binding->host_bits))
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

static const uint32_t *resolve_host_scalar_bits(const graph_tensor_binding *bindings,
                                                size_t count, const nvk_cudnn_tensor_view *tensor)
{
  for (size_t i = 0; i < count; ++i)
    if (bindings[i].is_by_value && bindings[i].uid == tensor->uid)
      return &bindings[i].host_bits;
  return NULL;
}

static float resolve_host_scalar(const graph_tensor_binding *bindings,
                                 size_t count, const nvk_cudnn_tensor_view *tensor)
{
  const uint32_t *bits = resolve_host_scalar_bits(bindings, count, tensor);
  float value = NAN;
  if (bits)
    memcpy(&value, bits, sizeof(value));
  return value;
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

static bool norm_storage_type(cudnnDataType_t type)
{
  return type == CUDNN_DATA_FLOAT || type == CUDNN_DATA_HALF ||
         type == CUDNN_DATA_BFLOAT16;
}

static bool tensor_axis_strides(const nvk_cudnn_tensor_view *tensor,
                                const nvk_cudnn_tensor_view *input,
                                uint64_t strides[5])
{
  if (!tensor->present || tensor->rank <= 0 || tensor->rank > input->rank)
    return false;
  const int leading_axes = input->rank - tensor->rank;
  for (int axis = 0; axis < input->rank; ++axis) {
    const int tensor_axis = axis - leading_axes;
    if (tensor_axis < 0) {
      strides[axis] = 0;
      continue;
    }
    const int64_t dimension = tensor->dimensions[tensor_axis];
    const int64_t stride = tensor->strides[tensor_axis];
    if ((dimension != 1 && dimension != input->dimensions[axis]) ||
        stride < 0)
      return false;
    strides[axis] = dimension == 1 && input->dimensions[axis] != 1
                        ? 0u : (uint64_t)stride;
  }
  return true;
}

static bool statistic_axis_strides(const nvk_cudnn_tensor_view *tensor,
                                   const nvk_cudnn_tensor_view *input,
                                   uint32_t axes, uint64_t strides[5])
{
  if (!tensor->present || tensor->data_type != CUDNN_DATA_FLOAT ||
      tensor->rank <= 0 || tensor->rank > input->rank)
    return false;
  int outer_axes = 0;
  for (int axis = 0; axis < input->rank; ++axis)
    if ((axes & (1u << axis)) == 0)
      ++outer_axes;
  if (tensor->rank != input->rank && tensor->rank != outer_axes)
    return false;

  int tensor_axis = 0;
  for (int axis = 0; axis < input->rank; ++axis) {
    if (tensor->rank == input->rank) {
      const int64_t stride = tensor->strides[tensor_axis];
      const int64_t expected = (axes & (1u << axis))
                                   ? 1 : input->dimensions[axis];
      if (tensor->dimensions[axis] != expected || stride < 0)
        return false;
      strides[axis] = (uint64_t)stride;
      ++tensor_axis;
    } else if ((axes & (1u << axis)) == 0) {
      const int64_t stride = tensor->strides[tensor_axis];
      if (tensor->dimensions[tensor_axis] != input->dimensions[axis])
        return false;
      if (stride < 0)
        return false;
      strides[axis] = (uint64_t)stride;
      ++tensor_axis;
    } else {
      strides[axis] = 0;
    }
  }
  return tensor_axis == tensor->rank;
}

static int32_t sdpa_host_int32(const graph_tensor_binding *bindings,
                               size_t count, const nvk_cudnn_tensor_view *tensor)
{
  const uint32_t *bits = resolve_host_scalar_bits(bindings, count, tensor);
  int32_t value = 0;
  if (bits)
    memcpy(&value, bits, sizeof(value));
  return value;
}

static cudnnStatus_t prepare_sdpa_band(const nvk_cudnn_sdpa_band_view *view,
                                       const graph_tensor_binding *bindings, size_t count,
                                       nvk_cudnn_sdpa_band *band)
{
  if (!view->fill.present)
    return CUDNN_STATUS_SUCCESS;
  if (resolve_host_scalar(bindings, count, &view->fill) != -INFINITY)
    return CUDNN_STATUS_NOT_SUPPORTED;
  band->present = 1;
  if (view->bound.present && view->bound.data_type == CUDNN_DATA_FLOAT) {
    const double value = resolve_host_scalar(bindings, count, &view->bound);
    if (!isfinite(value))
      return CUDNN_STATUS_BAD_PARAM;
    /* Sequence lengths fit in uint32_t, so larger bounds can saturate
       without changing the set of valid positions. */
    const double limit = 2.0 * UINT32_MAX;
    band->bound = (int64_t)ceil(fmin(fmax(value, -limit), limit));
  } else if (view->bound.present) {
    band->bound = sdpa_host_int32(bindings, count, &view->bound);
  }

  band->shifted = view->seq_q.present;
  if (!band->shifted)
    return CUDNN_STATUS_SUCCESS;
  const nvk_cudnn_tensor_view *lengths[] = {&view->seq_q, &view->seq_kv};
  for (size_t i = 0; i < 2; ++i) {
    nvk_cudnn_sdpa_length *length = &band->lengths[i];
    if (lengths[i]->is_by_value) {
      const int32_t value = sdpa_host_int32(bindings, count, lengths[i]);
      if (value < 0)
        return CUDNN_STATUS_BAD_PARAM;
      length->host_length = (uint32_t)value;
    } else {
      length->address = (uintptr_t)resolve_tensor(bindings, count, lengths[i]);
      length->batch_stride = (uint64_t)lengths[i]->strides[0];
      length->type = (uint32_t)lengths[i]->data_type;
    }
  }
  return CUDNN_STATUS_SUCCESS;
}

static float sdpa_keep_probability(const nvk_cudnn_graph_node_view *node)
{
  return node->sdpa_composite_dropout_scale.present
             ? (float)node->rng_keep_probability
             : 1.0f - node->sdpa_dropout_probability;
}

static cudnnStatus_t prepare_sdpa_arguments(const nvk_cudnn_graph_node_view *node,
                                   const graph_tensor_binding *bindings, size_t count,
                                   nvk_cudnn_sdpa_forward_params *params)
{
  const nvk_cudnn_tensor_view *tensors[] = {
      &node->x, &node->b, &node->w, &node->y,
      &node->sdpa_stats, &node->sdpa_max, &node->sdpa_sum_exp};
  for (size_t role = 0; role < NVK_SDPA_TENSOR_COUNT; ++role) {
    const nvk_cudnn_tensor_view *tensor = tensors[role];
    if (!tensor->present)
      continue;
    params->addresses[role] = (uintptr_t)resolve_tensor(bindings, count, tensor);
    for (size_t d = 0; d < 4; ++d)
      params->strides[role][d] = (uint64_t)tensor->strides[d];
    if (role <= NVK_SDPA_O)
      params->types[role] = (uint32_t)tensor->data_type;
  }
  params->host_scale = 1.0f;
  if (node->sdpa_scale.is_by_value)
    params->host_scale = resolve_host_scalar(bindings, count, &node->sdpa_scale);
  else if (node->sdpa_scale.present)
    params->device_scale = (uintptr_t)resolve_tensor(bindings, count, &node->sdpa_scale);

  const nvk_cudnn_tensor_view *lengths[] = {&node->sdpa_seq_q, &node->sdpa_seq_kv};
  for (size_t i = 0; i < 2; ++i) {
    if (!lengths[i]->present)
      continue;
    params->length_addresses[i] = (uintptr_t)resolve_tensor(bindings, count, lengths[i]);
    params->length_batch_strides[i] = (uint64_t)lengths[i]->strides[0];
    params->length_types[i] = (uint32_t)lengths[i]->data_type;
  }
  params->query_heads = (uint32_t)node->x.dimensions[1];
  params->key_heads = (uint32_t)node->b.dimensions[1];
  params->value_heads = (uint32_t)node->w.dimensions[1];
  params->query_length = (uint32_t)node->x.dimensions[2];
  params->kv_length = (uint32_t)node->b.dimensions[2];
  params->qk_depth = (uint32_t)node->x.dimensions[3];
  params->value_depth = (uint32_t)node->w.dimensions[3];
  params->stats_log2 = node->sdpa_stats_log2;
  const float keep = sdpa_keep_probability(node);
  params->dropout.inverse_keep = keep > 0.0f ? 1.0f / keep : 0.0f;
  if (keep > 0.0f)
    params->dropout.threshold = (uint32_t)((1.0 - (double)keep) * 4294967296.0);
  if (node->sdpa_dropout_seed.present) {
    params->dropout.seed_address = (uintptr_t)resolve_tensor(bindings, count, &node->sdpa_dropout_seed);
    params->dropout.offset_address = (uintptr_t)resolve_tensor(bindings, count, &node->sdpa_dropout_offset);
  }
  const nvk_cudnn_tensor_view *dump = &node->sdpa_dropout_dump;
  if (dump->present) {
    params->dropout.dump_address = (uintptr_t)resolve_tensor(bindings, count, dump);
    for (size_t d = 0; d < 4; ++d)
      params->dropout.dump_strides[d] = (uint64_t)dump->strides[d];
  }
  for (size_t side = 0; side < NVK_SDPA_BAND_SIDES; ++side) {
    cudnnStatus_t status = prepare_sdpa_band(&node->sdpa_bands[side], bindings, count,
                                             &params->bands[side]);
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
  }
  return CUDNN_STATUS_SUCCESS;
}

static void prepare_sdpa_bias(const nvk_cudnn_tensor_view *bias,
                              const graph_tensor_binding *bindings, size_t count,
                              nvk_cudnn_sdpa_bias_tensor *argument)
{
  if (!bias->present)
    return;
  argument->address = (uintptr_t)resolve_tensor(bindings, count, bias);
  argument->type = (uint32_t)bias->data_type;
  for (size_t axis = 0; axis < 4; ++axis)
    argument->strides[axis] = bias->dimensions[axis] == 1 ? 0 : (uint64_t)bias->strides[axis];
}

static cudnnStatus_t prepare_sdpa_backward_arguments(
    const nvk_cudnn_graph_node_view *node, const graph_tensor_binding *bindings,
    size_t count, nvk_cudnn_sdpa_backward_bias_params *arguments)
{
  nvk_cudnn_sdpa_backward_params *params = &arguments->base;
  cudnnStatus_t status = prepare_sdpa_arguments(node, bindings, count, &params->attention);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  const nvk_cudnn_tensor_view *tensors[] = {
      &node->sdpa_dq, &node->sdpa_dk, &node->sdpa_dv, &node->sdpa_dout};
  for (size_t role = 0; role < NVK_SDPA_GRADIENT_COUNT; ++role) {
    const nvk_cudnn_tensor_view *tensor = tensors[role];
    params->addresses[role] = (uintptr_t)resolve_tensor(bindings, count, tensor);
    params->types[role] = (uint32_t)tensor->data_type;
    for (size_t d = 0; d < 4; ++d)
      params->strides[role][d] = (uint64_t)tensor->strides[d];
  }
  const float keep = sdpa_keep_probability(node);
  if (node->sdpa_composite_one.present &&
      resolve_host_scalar(bindings, count, &node->sdpa_composite_one) != keep)
    return CUDNN_STATUS_NOT_SUPPORTED;
  if (node->sdpa_composite_dropout_scale.present &&
      resolve_host_scalar(bindings, count, &node->sdpa_composite_dropout_scale) !=
          params->attention.dropout.inverse_keep)
    return CUDNN_STATUS_NOT_SUPPORTED;
  if (node->sdpa_composite_padding_fill.present &&
      resolve_host_scalar(bindings, count, &node->sdpa_composite_padding_fill) != -INFINITY)
    return CUDNN_STATUS_NOT_SUPPORTED;
  const nvk_cudnn_tensor_view *saved[] = {&node->sdpa_composite_delta, &node->sdpa_composite_dq_accum};
  for (size_t i = 0; i < NVK_SDPA_SAVED_INTERMEDIATE_COUNT; ++i) {
    if (!saved[i]->present)
      continue;
    params->saved_addresses[i] = (uintptr_t)resolve_tensor(bindings, count, saved[i]);
    for (size_t d = 0; d < 4; ++d)
      params->saved_strides[i][d] = (uint64_t)saved[i]->strides[d];
  }
  arguments->batches = (uint32_t)node->x.dimensions[0];
  prepare_sdpa_bias(&node->sdpa_bias, bindings, count, &arguments->bias);
  if (node->sdpa_dbias.present) {
    const nvk_cudnn_tensor_view *dbias = &node->sdpa_dbias;
    arguments->dbias.address = (uintptr_t)resolve_tensor(bindings, count, dbias);
    arguments->dbias.type = (uint32_t)dbias->data_type;
    uint64_t elements = 1;
    for (size_t axis = 0; axis < 4; ++axis) {
      const uint64_t dimension = (uint64_t)dbias->dimensions[axis];
      if (dimension > UINT32_MAX / elements)
        return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
      elements *= dimension;
      arguments->dbias_dimensions[axis] = (uint32_t)dimension;
      arguments->dbias.strides[axis] = (uint64_t)dbias->strides[axis];
    }
  }
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t prepare_norm_forward_arguments(
    const nvk_cudnn_graph_node_view *node,
    const graph_tensor_binding *bindings, size_t binding_count,
    nvk_cudnn_norm_forward_params *params)
{
  const nvk_cudnn_tensor_view *x = &node->x;
  const nvk_cudnn_tensor_view *y = &node->y;
  const uint32_t rank = (uint32_t)x->rank;
  if (!x->present || !y->present || x->is_by_value || y->is_by_value ||
      x->rank < 2 || x->rank > 5 || y->rank != x->rank ||
      !norm_storage_type(x->data_type) || !norm_storage_type(y->data_type) ||
      !node->epsilon.present || !node->epsilon.is_by_value ||
      node->epsilon.data_type != CUDNN_DATA_FLOAT)
    return CUDNN_STATUS_NOT_SUPPORTED;
  if (node->workspace_size != 0)
    return CUDNN_STATUS_NOT_SUPPORTED;

  const uint32_t axes = node->normalization.axes;
  const uint32_t valid_axes = (1u << rank) - 1u;
  if (axes == 0 || (axes & ~valid_axes) != 0 ||
      node->normalization.rows == 0 || node->normalization.elements == 0)
    return CUDNN_STATUS_BAD_PARAM;

  size_t expected_rows = 1;
  size_t expected_elements = 1;
  for (uint32_t axis = 0; axis < rank; ++axis) {
    const int64_t dim = x->dimensions[axis];
    if (dim <= 0 || (uint64_t)dim > UINT32_MAX ||
        y->dimensions[axis] != dim || x->strides[axis] < 0 ||
        y->strides[axis] < 0)
      return CUDNN_STATUS_BAD_PARAM;
    size_t *product = (axes & (1u << axis))
                          ? &expected_elements : &expected_rows;
    if (!multiply_size(*product, (size_t)dim, product) ||
        *product > UINT32_MAX)
      return CUDNN_STATUS_NOT_SUPPORTED;
  }
  if (expected_rows != node->normalization.rows ||
      expected_elements != node->normalization.elements)
    return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;

  memset(params, 0, sizeof(*params));
  params->addresses[NVK_CUDNN_NORM_X] =
      (uint64_t)(uintptr_t)resolve_tensor(bindings, binding_count, x);
  params->addresses[NVK_CUDNN_NORM_Y] =
      (uint64_t)(uintptr_t)resolve_tensor(bindings, binding_count, y);
  if (!params->addresses[NVK_CUDNN_NORM_X] ||
      !params->addresses[NVK_CUDNN_NORM_Y])
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;

  params->rank = rank;
  params->axes = axes;
  params->rows = node->normalization.rows;
  params->elements = node->normalization.elements;
  params->is_rms = node->normalization.is_rms ? 1u : 0u;
  params->types[0] = (uint32_t)x->data_type;
  params->types[1] = (uint32_t)y->data_type;
  params->types[2] = node->b.present ? (uint32_t)node->b.data_type
                                    : (uint32_t)x->data_type;
  params->types[3] = node->w.present ? (uint32_t)node->w.data_type
                                    : (uint32_t)x->data_type;
  for (uint32_t axis = 0; axis < rank; ++axis) {
    params->dims[axis] = (uint32_t)x->dimensions[axis];
    params->strides[NVK_CUDNN_NORM_X][axis] = (uint64_t)x->strides[axis];
    params->strides[NVK_CUDNN_NORM_Y][axis] = (uint64_t)y->strides[axis];
  }

  const nvk_cudnn_tensor_view *affine_views[] = {&node->b, &node->w};
  const uint32_t affine_roles[] = {NVK_CUDNN_NORM_SCALE, NVK_CUDNN_NORM_BIAS};
  for (size_t index = 0; index < 2; ++index) {
    const nvk_cudnn_tensor_view *tensor = affine_views[index];
    if (!tensor->present)
      continue;
    if (tensor->is_by_value || !norm_storage_type(tensor->data_type) ||
        !tensor_axis_strides(tensor, x, params->strides[affine_roles[index]]))
      return CUDNN_STATUS_NOT_SUPPORTED;
    params->addresses[affine_roles[index]] = (uint64_t)(uintptr_t)
        resolve_tensor(bindings, binding_count, tensor);
    if (!params->addresses[affine_roles[index]])
      return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  }

  const nvk_cudnn_tensor_view *statistics[] = {&node->dx, &node->dw};
  const uint32_t statistic_roles[] = {
      NVK_CUDNN_NORM_MEAN, NVK_CUDNN_NORM_INV_STDDEV};
  for (size_t index = 0; index < 2; ++index) {
    const nvk_cudnn_tensor_view *tensor = statistics[index];
    if (!tensor->present)
      continue;
    if (tensor->is_by_value ||
        !statistic_axis_strides(tensor, x, axes,
                                params->strides[statistic_roles[index]]))
      return CUDNN_STATUS_NOT_SUPPORTED;
    params->addresses[statistic_roles[index]] = (uint64_t)(uintptr_t)
        resolve_tensor(bindings, binding_count, tensor);
    if (!params->addresses[statistic_roles[index]])
      return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  }
  return CUDNN_STATUS_SUCCESS;
}

static bool norm_backward_parameter_strides(
    const nvk_cudnn_tensor_view *tensor,
    const nvk_cudnn_tensor_view *input, uint32_t axes,
    uint64_t strides[5])
{
  if (!tensor->present || tensor->is_by_value || tensor->rank <= 0 ||
      tensor->rank > input->rank)
    return false;
  const int leading_axes = input->rank - tensor->rank;
  for (int axis = 0; axis < input->rank; ++axis) {
    const int tensor_axis = axis - leading_axes;
    const int64_t dimension = tensor_axis < 0
                                  ? 1 : tensor->dimensions[tensor_axis];
    const int64_t stride = tensor_axis < 0
                               ? 0 : tensor->strides[tensor_axis];
    const bool normalized = (axes & (UINT32_C(1) << axis)) != 0;
    if (stride < 0 || (normalized
                           ? (dimension != 1 &&
                              dimension != input->dimensions[axis])
                           : dimension != 1))
      return false;
    strides[axis] = dimension == 1 && input->dimensions[axis] != 1
                        ? 0u : (uint64_t)stride;
  }
  return true;
}

static cudnnStatus_t prepare_norm_backward_arguments(
    const nvk_cudnn_graph_node_view *node,
    const graph_tensor_binding *bindings, size_t binding_count,
    nvk_cudnn_norm_backward_params *params)
{
  const nvk_cudnn_tensor_view *x = &node->x;
  const nvk_cudnn_tensor_view *dy = &node->normalization_dy;
  const nvk_cudnn_tensor_view *dx = &node->y;
  const uint32_t rank = (uint32_t)x->rank;
  if (!x->present || !dy->present || !dx->present || !node->dw.present ||
      x->is_by_value || dy->is_by_value || dx->is_by_value ||
      node->dw.is_by_value || x->rank < 2 || x->rank > 5 ||
      dy->rank != x->rank || dx->rank != x->rank ||
      !norm_storage_type(x->data_type) ||
      !norm_storage_type(dy->data_type) ||
      !norm_storage_type(dx->data_type) ||
      node->dw.data_type != CUDNN_DATA_FLOAT || node->workspace_size != 0)
    return CUDNN_STATUS_NOT_SUPPORTED;
  if ((node->normalization.is_rms && node->dx.present) ||
      (!node->normalization.is_rms && !node->dx.present) ||
      (node->dx.present && node->dx.is_by_value) ||
      ((node->normalization_dscale.present ||
        node->normalization_dbias.present) && !node->b.present))
    return CUDNN_STATUS_BAD_PARAM;

  const uint32_t axes = node->normalization.axes;
  const uint32_t valid_axes = (UINT32_C(1) << rank) - 1u;
  if (axes == 0 || (axes & ~valid_axes) != 0 ||
      node->normalization.rows == 0 || node->normalization.elements == 0)
    return CUDNN_STATUS_BAD_PARAM;

  size_t expected_rows = 1;
  size_t expected_elements = 1;
  for (uint32_t axis = 0; axis < rank; ++axis) {
    const int64_t dim = x->dimensions[axis];
    if (dim <= 0 || (uint64_t)dim > UINT32_MAX ||
        dy->dimensions[axis] != dim || dx->dimensions[axis] != dim ||
        x->strides[axis] < 0 || dy->strides[axis] < 0 ||
        dx->strides[axis] < 0)
      return CUDNN_STATUS_BAD_PARAM;
    size_t *product = (axes & (UINT32_C(1) << axis))
                          ? &expected_elements : &expected_rows;
    if (!multiply_size(*product, (size_t)dim, product) ||
        *product > UINT32_MAX)
      return CUDNN_STATUS_NOT_SUPPORTED;
  }
  if (expected_rows != node->normalization.rows ||
      expected_elements != node->normalization.elements)
    return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;

  memset(params, 0, sizeof(*params));
  params->addresses[NVK_CUDNN_NORM_BACKWARD_X] =
      (uint64_t)(uintptr_t)resolve_tensor(bindings, binding_count, x);
  params->addresses[NVK_CUDNN_NORM_BACKWARD_DY] =
      (uint64_t)(uintptr_t)resolve_tensor(bindings, binding_count, dy);
  params->addresses[NVK_CUDNN_NORM_BACKWARD_SCALE] =
      (uint64_t)(uintptr_t)resolve_tensor(bindings, binding_count, &node->b);
  params->addresses[NVK_CUDNN_NORM_BACKWARD_MEAN] =
      (uint64_t)(uintptr_t)resolve_tensor(bindings, binding_count, &node->dx);
  params->addresses[NVK_CUDNN_NORM_BACKWARD_INV_STDDEV] =
      (uint64_t)(uintptr_t)resolve_tensor(bindings, binding_count, &node->dw);
  params->addresses[NVK_CUDNN_NORM_BACKWARD_DX] =
      (uint64_t)(uintptr_t)resolve_tensor(bindings, binding_count, dx);
  params->addresses[NVK_CUDNN_NORM_BACKWARD_DSCALE] =
      (uint64_t)(uintptr_t)resolve_tensor(
          bindings, binding_count, &node->normalization_dscale);
  params->addresses[NVK_CUDNN_NORM_BACKWARD_DBIAS] =
      (uint64_t)(uintptr_t)resolve_tensor(
          bindings, binding_count, &node->normalization_dbias);
  if (!params->addresses[NVK_CUDNN_NORM_BACKWARD_X] ||
      !params->addresses[NVK_CUDNN_NORM_BACKWARD_DY] ||
      !params->addresses[NVK_CUDNN_NORM_BACKWARD_INV_STDDEV] ||
      !params->addresses[NVK_CUDNN_NORM_BACKWARD_DX] ||
      (node->b.present &&
       !params->addresses[NVK_CUDNN_NORM_BACKWARD_SCALE]) ||
      (node->dx.present &&
       !params->addresses[NVK_CUDNN_NORM_BACKWARD_MEAN]) ||
      (node->normalization_dscale.present &&
       !params->addresses[NVK_CUDNN_NORM_BACKWARD_DSCALE]) ||
      (node->normalization_dbias.present &&
       !params->addresses[NVK_CUDNN_NORM_BACKWARD_DBIAS]))
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;

  params->rank = rank;
  params->axes = axes;
  params->rows = node->normalization.rows;
  params->elements = node->normalization.elements;
  params->is_rms = node->normalization.is_rms ? 1u : 0u;
  params->types[NVK_CUDNN_NORM_BACKWARD_X] = (uint32_t)x->data_type;
  params->types[NVK_CUDNN_NORM_BACKWARD_DY] = (uint32_t)dy->data_type;
  params->types[NVK_CUDNN_NORM_BACKWARD_SCALE] = node->b.present
      ? (uint32_t)node->b.data_type : (uint32_t)x->data_type;
  params->types[NVK_CUDNN_NORM_BACKWARD_MEAN] = CUDNN_DATA_FLOAT;
  params->types[NVK_CUDNN_NORM_BACKWARD_INV_STDDEV] = CUDNN_DATA_FLOAT;
  params->types[NVK_CUDNN_NORM_BACKWARD_DX] = (uint32_t)dx->data_type;
  params->types[NVK_CUDNN_NORM_BACKWARD_DSCALE] =
      node->normalization_dscale.present
          ? (uint32_t)node->normalization_dscale.data_type
          : (uint32_t)x->data_type;
  params->types[NVK_CUDNN_NORM_BACKWARD_DBIAS] =
      node->normalization_dbias.present
          ? (uint32_t)node->normalization_dbias.data_type
          : (uint32_t)x->data_type;
  for (uint32_t axis = 0; axis < rank; ++axis) {
    params->dims[axis] = (uint32_t)x->dimensions[axis];
    params->strides[NVK_CUDNN_NORM_BACKWARD_X][axis] =
        (uint64_t)x->strides[axis];
    params->strides[NVK_CUDNN_NORM_BACKWARD_DY][axis] =
        (uint64_t)dy->strides[axis];
    params->strides[NVK_CUDNN_NORM_BACKWARD_DX][axis] =
        (uint64_t)dx->strides[axis];
  }

  if (node->b.present) {
    if (!norm_storage_type(node->b.data_type) ||
        !norm_backward_parameter_strides(
            &node->b, x, axes,
            params->strides[NVK_CUDNN_NORM_BACKWARD_SCALE]))
      return CUDNN_STATUS_NOT_SUPPORTED;
  }
  if (node->dx.present &&
      !statistic_axis_strides(&node->dx, x, axes,
          params->strides[NVK_CUDNN_NORM_BACKWARD_MEAN]))
    return CUDNN_STATUS_NOT_SUPPORTED;
  if (!statistic_axis_strides(&node->dw, x, axes,
          params->strides[NVK_CUDNN_NORM_BACKWARD_INV_STDDEV]))
    return CUDNN_STATUS_NOT_SUPPORTED;
  if (node->normalization_dscale.present) {
    if (!norm_storage_type(node->normalization_dscale.data_type) ||
        !norm_backward_parameter_strides(
            &node->normalization_dscale, x, axes,
            params->strides[NVK_CUDNN_NORM_BACKWARD_DSCALE]))
      return CUDNN_STATUS_NOT_SUPPORTED;
  }
  if (node->normalization_dbias.present) {
    if (!norm_storage_type(node->normalization_dbias.data_type) ||
        !norm_backward_parameter_strides(
            &node->normalization_dbias, x, axes,
            params->strides[NVK_CUDNN_NORM_BACKWARD_DBIAS]))
      return CUDNN_STATUS_NOT_SUPPORTED;
  }
  return CUDNN_STATUS_SUCCESS;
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
    size_t matrix_span, size_t element_bytes)
{
  if (!tensor || !element_bytes || matrix_span == 0)
    return false;
  size_t maximum_offset = matrix_span - 1u;
  for (int axis = 0; axis < batch_rank; ++axis) {
    size_t extent = 0;
    if (!multiply_size(batch_dimensions[axis] - 1u, batch_strides[axis],
                       &extent) ||
        !add_size(maximum_offset, extent, &maximum_offset))
      return false;
  }
  if (maximum_offset == SIZE_MAX ||
      maximum_offset + 1u > tensor->storage_bytes / element_bytes)
    return false;
  return true;
}

static cudaDataType_t matmul_cuda_data_type(cudnnDataType_t type)
{
  switch (type) {
  case CUDNN_DATA_FLOAT:
    return CUDA_R_32F;
  case CUDNN_DATA_HALF:
    return CUDA_R_16F;
  case CUDNN_DATA_BFLOAT16:
    return CUDA_R_16BF;
  default:
    return (cudaDataType_t)-1;
  }
}

static uint32_t pointwise_storage(cudnnDataType_t type)
{
  switch (type) {
  case CUDNN_DATA_FLOAT:
    return NVK_GEMM_TYPE_F32;
  case CUDNN_DATA_HALF:
    return NVK_GEMM_TYPE_F16;
  case CUDNN_DATA_BFLOAT16:
    return NVK_GEMM_TYPE_BF16;
  default:
    return UINT32_MAX;
  }
}

static cudnnStatus_t execute_graph_softmax(
    cudnnHandle_t handle, const nvk_cudnn_graph_node_view *node,
    const graph_tensor_binding *bindings, size_t binding_count)
{
  const nvk_cudnn_tensor_view *tensors[] = {
      [NVK_CUDNN_GRAPH_SOFTMAX_X] = &node->x,
      [NVK_CUDNN_GRAPH_SOFTMAX_Y] = &node->y,
      [NVK_CUDNN_GRAPH_SOFTMAX_STATS] = &node->sdpa_stats,
      [NVK_CUDNN_GRAPH_SOFTMAX_MAX] = &node->sdpa_max,
      [NVK_CUDNN_GRAPH_SOFTMAX_SUM_EXP] = &node->sdpa_sum_exp};
  nvk_cudnn_graph_softmax_sink_params params = {
      .base = {
          .x_type = pointwise_storage(node->x.data_type),
          .y_type = pointwise_storage(node->y.data_type),
          .stats_log2 = node->sdpa_stats_log2},
      .sink_address = (uintptr_t)resolve_tensor(bindings, binding_count, &node->sdpa_sink),
      .sink_head_stride = (uint64_t)node->sdpa_sink.strides[1]};
  for (size_t role = 0; role < sizeof(tensors) / sizeof(tensors[0]); ++role) {
    const nvk_cudnn_tensor_view *view = tensors[role];
    if (!view->present)
      continue;
    params.base.addresses[role] = (uintptr_t)resolve_tensor(bindings, binding_count, view);
    for (size_t axis = 0; axis < 4; ++axis)
      params.base.strides[role][axis] = (uint64_t)view->strides[axis];
  }
  for (size_t axis = 0; axis < 4; ++axis)
    params.base.dimensions[axis] = (uint32_t)node->x.dimensions[axis];
  return nvk_cudnn_graph_softmax_launch(handle, &params);
}

static bool pointwise_mode_uses_b(cudnnPointwiseMode_t mode)
{
  switch (mode) {
  case CUDNN_POINTWISE_ADD:
  case CUDNN_POINTWISE_MUL:
  case CUDNN_POINTWISE_SUB:
  case CUDNN_POINTWISE_DIV:
  case CUDNN_POINTWISE_MIN:
  case CUDNN_POINTWISE_MAX:
    return true;
  default:
    return false;
  }
}

static cudnnStatus_t validate_pointwise_grid(uint64_t items)
{
  CUdevice device = 0;
  int max_grid_x = 0;
  CUresult result = cuDeviceGet(&device, 0);
  if (result == CUDA_SUCCESS)
    result = cuDeviceGetAttribute(&max_grid_x, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, device);
  if (result != CUDA_SUCCESS)
    return CUDNN_STATUS_EXECUTION_FAILED_CUDA_DRIVER;
  if (max_grid_x <= 0 || (items + 127u) / 128u > (uint64_t)max_grid_x)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t make_rng_arguments(const nvk_cudnn_graph_node_view *node,
                                        nvk_cudnn_rng_bernoulli_params *p)
{
  const nvk_cudnn_tensor_view *output = &node->y;
  const int leading = 5 - output->rank;
  uint64_t count = 1;
  for (int axis = 0; axis < 5; ++axis) {
    p->dimensions[axis] = 1;
    if (axis < leading)
      continue;
    const int64_t dim = output->dimensions[axis - leading];
    const int64_t stride = output->strides[axis - leading];
    if (dim <= 0 || (uint64_t)dim > UINT32_MAX / count ||
        (dim > 1 && (stride <= 0 || stride > UINT32_MAX)))
      return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    p->dimensions[axis] = (uint32_t)dim;
    p->strides[axis] = dim > 1 ? (uint32_t)stride : 0;
    count *= (uint64_t)dim;
  }
  p->count = (uint32_t)count;
  p->y_type = pointwise_storage(output->data_type);
  if (p->y_type == UINT32_MAX)
    return CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
  if (node->sdpa_dropout_seed.data_type == CUDNN_DATA_INT32)
    p->flags |= NVK_CUDNN_RNG_SEED_INT32;
  if (node->sdpa_dropout_offset.data_type == CUDNN_DATA_INT32)
    p->flags |= NVK_CUDNN_RNG_OFFSET_INT32;
  if (node->rng_seed_immediate) {
    p->seed = node->rng_seed;
    p->flags |= NVK_CUDNN_RNG_SEED_IMMEDIATE;
  }
  // Frontend versions can evaluate the forward and backward keep probability
  // at different precisions. Round both to the FP32 used by the SDPA kernels.
  const float keep = (float)node->rng_keep_probability;
  const double cutoff = (1.0 - (double)keep) * 0x1p32;
  if (cutoff >= 0x1p32)
    p->flags |= NVK_CUDNN_RNG_ALWAYS_ZERO;
  else
    p->threshold = (uint32_t)cutoff;
  return validate_pointwise_grid(count);
}

static cudnnStatus_t make_pointwise_predicate_arguments(
    const nvk_cudnn_graph_node_view *node, pointwise_arguments *arguments, uint32_t kind)
{
  nvk_cudnn_pointwise_predicate_params *p = &arguments->predicate_params;
  const bool index = kind == NVK_CUDNN_POINTWISE_GEN_INDEX;
  const bool select = kind == NVK_CUDNN_POINTWISE_BINARY_SELECT;
  const int rank = node->y.rank;
  p->kind = kind;
  arguments->predicate = true;
  if (index)
    p->axis = (uint32_t)(node->pointwise_axis + 5 - rank);
  if (select) {
    p->x_type = node->x.is_by_value ? NVK_CUDNN_POINTWISE_HOST_VALUE_F32
                                    : pointwise_storage(node->x.data_type);
    p->b_type = node->b.is_by_value ? NVK_CUDNN_POINTWISE_HOST_VALUE_F32
                                    : pointwise_storage(node->b.data_type);
    p->z_type = pointwise_storage(node->y.data_type);
  }

  const nvk_cudnn_tensor_view *views[] = {&node->x, &node->b, &node->pointwise_t, &node->y};
  uint32_t *strides[] = {p->x_strides, p->b_strides, p->t_strides, p->z_strides};
  uint64_t count = 1;
  for (int axis = 0; axis < 5; ++axis) {
    const int logical_axis = axis - (5 - rank);
    p->dimensions[axis] = 1;
    if (logical_axis < 0)
      continue;
    const int64_t dim = node->y.dimensions[logical_axis];
    if (dim <= 0 || (uint64_t)dim > UINT32_MAX / count)
      return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    p->dimensions[axis] = (uint32_t)dim;
    count *= (uint64_t)dim;
    for (size_t role = index ? 3 : 0; role < sizeof(views) / sizeof(views[0]); ++role) {
      const nvk_cudnn_tensor_view *view = views[role];
      if (!view->present || view->is_by_value || view->dimensions[logical_axis] == 1)
        continue;
      const int64_t stride = view->strides[logical_axis];
      if (stride < 0 || stride > UINT32_MAX)
        return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
      strides[role][axis] = (uint32_t)stride;
    }
  }
  p->count = (uint32_t)count;
  return validate_pointwise_grid(index || select ? count : (count + 7u) / 8u);
}

static cudnnStatus_t make_pointwise_arguments(
    const nvk_cudnn_graph_node_view *node, pointwise_arguments *arguments)
{
  nvk_cudnn_pointwise_params *p = &arguments->params;
  memset(arguments, 0, sizeof(*arguments));
  switch ((cudnnPointwiseMode_t)node->pointwise_mode) {
  case CUDNN_POINTWISE_ADD:
    p->kind = NVK_CUDNN_POINTWISE_ADD;
    break;
  case CUDNN_POINTWISE_MUL:
    p->kind = NVK_CUDNN_POINTWISE_MUL;
    break;
  case CUDNN_POINTWISE_RELU_FWD:
    p->kind = NVK_CUDNN_POINTWISE_RELU_FWD;
    break;
  case CUDNN_POINTWISE_SUB:
    p->kind = node->pointwise_safe_softmax ? NVK_CUDNN_POINTWISE_SOFTMAX_SUB
                                            : NVK_CUDNN_POINTWISE_SUB;
    break;
  case CUDNN_POINTWISE_DIV:
    p->kind = node->pointwise_safe_softmax ? NVK_CUDNN_POINTWISE_SOFTMAX_DIV
                                            : NVK_CUDNN_POINTWISE_DIV;
    break;
  case CUDNN_POINTWISE_EXP:
    p->kind = NVK_CUDNN_POINTWISE_EXP;
    break;
  case CUDNN_POINTWISE_LOG:
    p->kind = NVK_CUDNN_POINTWISE_LOG;
    break;
  case CUDNN_POINTWISE_ABS:
    p->kind = NVK_CUDNN_POINTWISE_ABS;
    break;
  case CUDNN_POINTWISE_NEG:
    p->kind = NVK_CUDNN_POINTWISE_NEG;
    break;
  case CUDNN_POINTWISE_IDENTITY:
    p->kind = NVK_CUDNN_POINTWISE_IDENTITY;
    break;
  case CUDNN_POINTWISE_SQRT:
    p->kind = NVK_CUDNN_POINTWISE_SQRT;
    break;
  case CUDNN_POINTWISE_RSQRT:
    p->kind = NVK_CUDNN_POINTWISE_RSQRT;
    break;
  case CUDNN_POINTWISE_RECIPROCAL:
    p->kind = NVK_CUDNN_POINTWISE_RECIPROCAL;
    break;
  case CUDNN_POINTWISE_MIN:
    p->kind = NVK_CUDNN_POINTWISE_MIN;
    break;
  case CUDNN_POINTWISE_MAX:
    p->kind = NVK_CUDNN_POINTWISE_MAX;
    break;
  case CUDNN_POINTWISE_TANH_FWD:
    p->kind = NVK_CUDNN_POINTWISE_TANH_FWD;
    break;
  case CUDNN_POINTWISE_SIGMOID_FWD:
    p->kind = NVK_CUDNN_POINTWISE_SIGMOID_FWD;
    break;
  case CUDNN_POINTWISE_ELU_FWD:
    p->kind = NVK_CUDNN_POINTWISE_ELU_FWD;
    break;
  case CUDNN_POINTWISE_SWISH_FWD:
    p->kind = NVK_CUDNN_POINTWISE_SWISH_FWD;
    break;
  case CUDNN_POINTWISE_GEN_INDEX:
    return make_pointwise_predicate_arguments(node, arguments, NVK_CUDNN_POINTWISE_GEN_INDEX);
  case CUDNN_POINTWISE_CMP_EQ:
    return make_pointwise_predicate_arguments(node, arguments, NVK_CUDNN_POINTWISE_CMP_EQ);
  case CUDNN_POINTWISE_CMP_NEQ:
    return make_pointwise_predicate_arguments(node, arguments, NVK_CUDNN_POINTWISE_CMP_NEQ);
  case CUDNN_POINTWISE_CMP_GT:
    return make_pointwise_predicate_arguments(node, arguments, NVK_CUDNN_POINTWISE_CMP_GT);
  case CUDNN_POINTWISE_CMP_GE:
    return make_pointwise_predicate_arguments(node, arguments, NVK_CUDNN_POINTWISE_CMP_GE);
  case CUDNN_POINTWISE_CMP_LT:
    return make_pointwise_predicate_arguments(node, arguments, NVK_CUDNN_POINTWISE_CMP_LT);
  case CUDNN_POINTWISE_CMP_LE:
    return make_pointwise_predicate_arguments(node, arguments, NVK_CUDNN_POINTWISE_CMP_LE);
  case CUDNN_POINTWISE_BINARY_SELECT:
    return make_pointwise_predicate_arguments(node, arguments, NVK_CUDNN_POINTWISE_BINARY_SELECT);
  default:
    return CUDNN_STATUS_NOT_SUPPORTED;
  }
  const bool binary = pointwise_mode_uses_b(
      (cudnnPointwiseMode_t)node->pointwise_mode);
  const int rank = node->y.rank;
  if (rank < 3 || rank > 5 || !node->x.present || !node->y.present ||
      node->x.rank != rank || binary != node->b.present ||
      (binary && node->b.rank != rank))
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  const bool x_host_value = node->x.is_by_value;
  const bool b_host_value = binary && node->b.is_by_value;
  if ((x_host_value && (!binary || node->x.data_type != CUDNN_DATA_FLOAT)) ||
      (b_host_value && node->b.data_type != CUDNN_DATA_FLOAT))
    return CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
  p->x_type = pointwise_storage(node->x.data_type);
  p->b_type = binary ? pointwise_storage(node->b.data_type) : NVK_GEMM_TYPE_F32;
  p->z_type = pointwise_storage(node->y.data_type);
  if (p->x_type == UINT32_MAX || p->b_type == UINT32_MAX || p->z_type == UINT32_MAX)
    return CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
  if (x_host_value)
    p->x_type = NVK_CUDNN_POINTWISE_HOST_VALUE_F32;
  if (b_host_value)
    p->b_type = NVK_CUDNN_POINTWISE_HOST_VALUE_F32;
  if (node->nan_propagation != 0 && node->nan_propagation != 1)
    return CUDNN_STATUS_NOT_SUPPORTED;
  if (p->kind == NVK_CUDNN_POINTWISE_RELU_FWD &&
      (isnan(node->relu_lower) || isnan(node->relu_upper) ||
                  node->relu_lower > node->relu_upper || !isfinite(node->relu_lower_slope)))
    return CUDNN_STATUS_BAD_PARAM;

  uint64_t count = 1;
  bool dense = !node->pointwise_safe_softmax && !x_host_value && !b_host_value && rank < 5 &&
               p->x_type == NVK_GEMM_TYPE_F32 &&
               p->b_type == NVK_GEMM_TYPE_F32 && p->z_type == NVK_GEMM_TYPE_F32 &&
               node->x.storage_bytes / sizeof(float) <= (uint64_t)UINT32_MAX + 1 &&
               node->b.storage_bytes / sizeof(float) <= (uint64_t)UINT32_MAX + 1;
  const nvk_cudnn_tensor_view *views[] = {&node->x, &node->b, &node->y};
  uint32_t *strides[] = {p->x_strides, p->b_strides, p->z_strides};
  for (int axis = 4; axis >= 0; --axis) {
    const int logical_axis = axis - (5 - rank);
    if (logical_axis < 0) {
      p->dimensions[axis] = 1;
      continue;
    }
    const int64_t dim = node->y.dimensions[logical_axis];
    if (dim <= 0 || (uint64_t)dim > UINT32_MAX / count)
      return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    p->dimensions[axis] = (uint32_t)dim;
    dense = dense && node->y.strides[logical_axis] == (int64_t)count;
    count *= (uint64_t)dim;
    for (size_t role = 0; role < sizeof(views) / sizeof(views[0]); ++role) {
      if (!views[role]->present)
        continue;
      const int64_t extent = views[role]->dimensions[logical_axis];
      const int64_t stride = views[role]->strides[logical_axis];
      if ((extent != dim && extent != 1) || stride < 0 || stride > UINT32_MAX)
        return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
      strides[role][axis] = (extent == 1 && dim != 1) ? 0 : (uint32_t)stride;
    }
  }
  p->count = (uint32_t)count;
  p->alpha1 = node->alpha1;
  p->alpha2 = node->alpha2;
  p->relu_lower = node->relu_lower;
  p->relu_upper = node->relu_upper;
  p->relu_slope = node->relu_lower_slope;
  p->elu_alpha = node->elu_alpha;
  p->swish_beta = node->swish_beta;
  p->propagate_nan = (uint32_t)node->nan_propagation;
  arguments->strided = !dense;
  arguments->host_value = x_host_value || b_host_value;

  return validate_pointwise_grid(count);
}

static cudnnStatus_t make_matmul_arguments(
    const nvk_cudnn_graph_node_view *node, matmul_arguments *arguments)
{
  if (!node || !arguments || !node->x.present || !node->w.present ||
      !node->y.present || node->x.rank < 2 || node->x.rank > 4 ||
      node->w.rank != node->x.rank || node->y.rank != node->x.rank ||
      node->matmul.compute_type != CUDNN_DATA_FLOAT ||
      node->workspace_size != 0)
    return CUDNN_STATUS_NOT_SUPPORTED;

  if (!nvk_cudnn_float_storage_bytes(node->x.data_type) ||
      !nvk_cudnn_float_storage_bytes(node->w.data_type) ||
      !nvk_cudnn_float_storage_bytes(node->y.data_type) ||
      node->x.data_type != node->w.data_type ||
      (node->y.data_type != node->x.data_type &&
       node->y.data_type != CUDNN_DATA_FLOAT))
    return CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;

  memset(arguments, 0, sizeof(*arguments));
  arguments->a_type = matmul_cuda_data_type(node->x.data_type);
  arguments->b_type = matmul_cuda_data_type(node->w.data_type);
  arguments->c_type = matmul_cuda_data_type(node->y.data_type);
  arguments->a_element_bytes = nvk_cudnn_float_storage_bytes(node->x.data_type);
  arguments->b_element_bytes = nvk_cudnn_float_storage_bytes(node->w.data_type);
  arguments->c_element_bytes = nvk_cudnn_float_storage_bytes(node->y.data_type);
  if (arguments->a_type == (cudaDataType_t)-1 ||
      arguments->b_type == (cudaDataType_t)-1 ||
      arguments->c_type == (cudaDataType_t)-1 ||
      !arguments->a_element_bytes || !arguments->b_element_bytes ||
      !arguments->c_element_bytes)
    return CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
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
                                   a_matrix_span,
                                   arguments->a_element_bytes) ||
      !validate_matmul_tensor_span(&node->w, batch_rank,
                                   arguments->batch_dimensions,
                                   arguments->b_batch_strides,
                                   b_matrix_span,
                                   arguments->b_element_bytes) ||
      !validate_matmul_tensor_span(&node->y, batch_rank,
                                   arguments->batch_dimensions,
                                   arguments->c_batch_strides,
                                   c_matrix_span,
                                   arguments->c_element_bytes))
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
                                        size_t element_bytes,
                                        CUdeviceptr *pointer)
{
  size_t byte_offset = 0;
  uintptr_t base_address = (uintptr_t)base;
  if (!element_bytes ||
      !multiply_size(offset, element_bytes, &byte_offset) ||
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
        !pointer_with_element_offset(a_base, a_offset,
                                     arguments->a_element_bytes, &a_pointer) ||
        !pointer_with_element_offset(b_base, b_offset,
                                     arguments->b_element_bytes, &b_pointer) ||
        !pointer_with_element_offset(c_base, c_offset,
                                     arguments->c_element_bytes, &c_pointer))
      return CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND;

    cublasStatus_t blas_status;
    cublasOperation_t trans_a;
    cublasOperation_t trans_b;
    int gemm_m, gemm_n;
    const void *gemm_a;
    const void *gemm_b;
    cudaDataType_t gemm_a_type;
    cudaDataType_t gemm_b_type;
    int gemm_lda, gemm_ldb;
    if (arguments->row_major_output) {
      trans_a = transpose_opposite(arguments->trans_b);
      trans_b = transpose_opposite(arguments->trans_a);
      gemm_m = arguments->n;
      gemm_n = arguments->m;
      gemm_a = (const void *)(uintptr_t)b_pointer;
      gemm_b = (const void *)(uintptr_t)a_pointer;
      gemm_a_type = arguments->b_type;
      gemm_b_type = arguments->a_type;
      gemm_lda = arguments->ldb;
      gemm_ldb = arguments->lda;
    } else {
      trans_a = arguments->trans_a;
      trans_b = arguments->trans_b;
      gemm_m = arguments->m;
      gemm_n = arguments->n;
      gemm_a = (const void *)(uintptr_t)a_pointer;
      gemm_b = (const void *)(uintptr_t)b_pointer;
      gemm_a_type = arguments->a_type;
      gemm_b_type = arguments->b_type;
      gemm_lda = arguments->lda;
      gemm_ldb = arguments->ldb;
    }
    if (arguments->a_type == CUDA_R_32F &&
        arguments->b_type == CUDA_R_32F &&
        arguments->c_type == CUDA_R_32F) {
      blas_status = cublasSgemm_v2(
          blas, trans_a, trans_b, gemm_m, gemm_n, arguments->k, &alpha,
          (const float *)gemm_a, gemm_lda, (const float *)gemm_b, gemm_ldb,
          &beta, (float *)(uintptr_t)c_pointer, arguments->ldc);
    } else {
      blas_status = cublasGemmEx(
          blas, trans_a, trans_b, gemm_m, gemm_n, arguments->k,
          &alpha, gemm_a, gemm_a_type, gemm_lda,
          gemm_b, gemm_b_type, gemm_ldb, &beta,
          (void *)(uintptr_t)c_pointer, arguments->c_type, arguments->ldc,
          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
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
  if (!view->present || (view->rank != 4 && view->rank != 5) ||
      !nvk_cudnn_float_storage_bytes(view->data_type))
    return CUDNN_STATUS_NOT_SUPPORTED;
  int dimensions[5];
  int strides[5];
  for (int axis = 0; axis < view->rank; ++axis) {
    if (!int_value(view->dimensions[axis], &dimensions[axis]) ||
        !int_value(view->strides[axis], &strides[axis]) ||
        dimensions[axis] <= 0 || strides[axis] <= 0)
      return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  }

  cudnnStatus_t status = cudnnCreateTensorDescriptor(descriptor);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = cudnnSetTensorNdDescriptor(
      *descriptor, view->data_type, view->rank, dimensions, strides);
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
  if (!view->present || (view->rank != 4 && view->rank != 5) ||
      !nvk_cudnn_float_storage_bytes(view->data_type))
    return CUDNN_STATUS_NOT_SUPPORTED;
  cudnnTensorFormat_t format;
  if (!nvk_cudnn_convolution_filter_format(view, &format))
    return CUDNN_STATUS_NOT_SUPPORTED_LAYOUT;
  int dimensions[5];
  for (int axis = 0; axis < view->rank; ++axis) {
    if (!int_value(view->dimensions[axis], &dimensions[axis]) ||
        dimensions[axis] <= 0)
      return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  }
  cudnnStatus_t status = cudnnCreateFilterDescriptor(descriptor);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = cudnnSetFilterNdDescriptor(*descriptor, view->data_type,
                                      format, view->rank, dimensions);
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
  const int rank = view->spatial_dimensions;
  if ((rank != 2 && rank != 3) || view->group_count <= 0 ||
      view->compute_type != CUDNN_DATA_FLOAT)
    return CUDNN_STATUS_NOT_SUPPORTED;
  int pre[3], post[3], stride[3], dilation[3];
  for (int axis = 0; axis < rank; ++axis) {
    if (!int_value(view->pre_padding[axis], &pre[axis]) ||
        !int_value(view->post_padding[axis], &post[axis]) ||
        !int_value(view->stride[axis], &stride[axis]) ||
        !int_value(view->dilation[axis], &dilation[axis]) ||
        pre[axis] < 0 || post[axis] < 0 || stride[axis] <= 0 || dilation[axis] <= 0)
      return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  }
  if (view->mode != CUDNN_CONVOLUTION &&
      view->mode != CUDNN_CROSS_CORRELATION)
    return CUDNN_STATUS_NOT_SUPPORTED;

  cudnnStatus_t status = cudnnCreateConvolutionDescriptor(descriptor);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = nvk_cudnn_set_convolution_geometry(
      *descriptor, rank, pre, post, stride, dilation, view->mode, view->compute_type);
  if (status == CUDNN_STATUS_SUCCESS)
    status = cudnnSetConvolutionGroupCount(*descriptor, view->group_count);
  if (status != CUDNN_STATUS_SUCCESS) {
    (void)cudnnDestroyConvolutionDescriptor(*descriptor);
    *descriptor = NULL;
  }
  return status;
}

static nvk_cudnn_pointwise_kernel_kind pointwise_kernel_kind(
    const nvk_cudnn_graph_node_view *node, const pointwise_arguments *arguments)
{
  if (arguments->predicate)
    return NVK_CUDNN_POINTWISE_PREDICATE_KERNEL;
  if (node->pointwise_safe_softmax)
    return NVK_CUDNN_POINTWISE_SOFTMAX_KERNEL;
  if (arguments->host_value)
    return NVK_CUDNN_POINTWISE_HOST_VALUE_KERNEL;
  return arguments->strided ? NVK_CUDNN_POINTWISE_STRIDED_KERNEL
                            : NVK_CUDNN_POINTWISE_DENSE_KERNEL;
}

cudnnStatus_t nvk_cudnn_graph_kernel_mask(
    const nvk_cudnn_graph_node_view *nodes, size_t count, unsigned *mask,
    bool *fully_cacheable)
{
  *mask = 0;
  *fully_cacheable = count != 0;
  for (size_t index = 0; index < count; ++index) {
    const nvk_cudnn_graph_node_view *node = &nodes[index];
    if (node->op_kind == NVK_CUDNN_GRAPH_POINTWISE) {
      pointwise_arguments arguments;
      cudnnStatus_t status = make_pointwise_arguments(node, &arguments);
      if (status != CUDNN_STATUS_SUCCESS)
        return status;
      *mask |= 1u << pointwise_kernel_kind(node, &arguments);
    } else if (node->op_kind == NVK_CUDNN_GRAPH_RNG) {
      *mask |= 1u << NVK_CUDNN_POINTWISE_BERNOULLI_KERNEL;
    } else {
      *fully_cacheable = false;
    }
  }
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t prepare_graph_kernel(
    nvk_cudnn_pointwise_kernel_kind kind,
    const nvk_cudnn_pointwise_kernel *cached_kernels,
    nvk_cudnn_pointwise_kernel *kernel)
{
  if (cached_kernels && cached_kernels[kind].function) {
    *kernel = cached_kernels[kind];
    return CUDNN_STATUS_SUCCESS;
  }
  return nvk_cudnn_resolve_pointwise_kernel(kind, kernel);
}

static cudnnStatus_t prepare_node(cudnnHandle_t handle,
                                 const nvk_cudnn_graph_node_view *node,
                                 const nvk_cudnn_pointwise_kernel *cached_kernels,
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
    if (node->workspace_size != 0)
      return CUDNN_STATUS_NOT_SUPPORTED;
    return nvk_cudnn_prepare_convolution(handle, prepared->x, prepared->w, prepared->y,
                                         prepared->convolution, NVK_CUDNN_CONV_FORWARD);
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
    if (node->workspace_size != 0)
      return CUDNN_STATUS_NOT_SUPPORTED;
    return nvk_cudnn_prepare_convolution(handle, prepared->dx, prepared->w, prepared->b,
                                         prepared->convolution, NVK_CUDNN_CONV_INPUT_GRADIENT);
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
    if (node->workspace_size != 0)
      return CUDNN_STATUS_NOT_SUPPORTED;
    return nvk_cudnn_prepare_convolution(handle, prepared->x, prepared->dw, prepared->b,
                                         prepared->convolution, NVK_CUDNN_CONV_FILTER_GRADIENT);
  }
  case NVK_CUDNN_GRAPH_POINTWISE:
    if (node->workspace_size != 0)
      return CUDNN_STATUS_NOT_SUPPORTED;
    status = make_pointwise_arguments(node, &prepared->pointwise);
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
    return prepare_graph_kernel(pointwise_kernel_kind(node, &prepared->pointwise),
                                cached_kernels, &prepared->kernel);
  case NVK_CUDNN_GRAPH_RNG:
    if (node->workspace_size != 0)
      return CUDNN_STATUS_NOT_SUPPORTED;
    status = make_rng_arguments(node, &prepared->rng);
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
    return prepare_graph_kernel(NVK_CUDNN_POINTWISE_BERNOULLI_KERNEL,
                                cached_kernels, &prepared->kernel);
  case NVK_CUDNN_GRAPH_REDUCTION:
    return node->workspace_size == 0 ? CUDNN_STATUS_SUCCESS
                                     : CUDNN_STATUS_NOT_SUPPORTED;
  case NVK_CUDNN_GRAPH_SOFTMAX_FORWARD:
    return node->workspace_size == 0 ? nvk_cudnn_graph_softmax_prepare(handle, node->sdpa_sink.present)
                                     : CUDNN_STATUS_NOT_SUPPORTED;
  case NVK_CUDNN_GRAPH_RESAMPLE_FORWARD:
  case NVK_CUDNN_GRAPH_RESAMPLE_BACKWARD:
  case NVK_CUDNN_GRAPH_BATCHNORM_INFERENCE:
  case NVK_CUDNN_GRAPH_BATCHNORM_TRAINING:
  case NVK_CUDNN_GRAPH_BATCHNORM_BACKWARD:
  case NVK_CUDNN_GRAPH_SDPA_FORWARD:
  case NVK_CUDNN_GRAPH_SDPA_BACKWARD:
    return CUDNN_STATUS_SUCCESS; // All tensor geometry was checked at plan creation.
  case NVK_CUDNN_GRAPH_FEATURE_NORM_FORWARD:
    return node->workspace_size == 0 ? CUDNN_STATUS_SUCCESS
                                     : CUDNN_STATUS_NOT_SUPPORTED;
  case NVK_CUDNN_GRAPH_FEATURE_NORM_BACKWARD:
    return node->workspace_size == 0 ? CUDNN_STATUS_SUCCESS
                                     : CUDNN_STATUS_NOT_SUPPORTED;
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

static cudnnStatus_t prepare_graph_modules(const nvk_cudnn_graph_plan_view *view,
                                          cudnnHandle_t handle,
                                          cublasHandle_t *blas_out)
{
  bool needs_blas = false;
  for (size_t index = 0; index < view->node_count; ++index) {
    const nvk_cudnn_graph_node_view *node = &view->nodes[index];
    cudnnStatus_t status;
    if (node->op_kind == NVK_CUDNN_GRAPH_BATCHNORM_INFERENCE) {
      status = nvk_cudnn_graph_batchnorm_prepare(handle);
      if (status != CUDNN_STATUS_SUCCESS)
        return status;
    }
    if (node->op_kind == NVK_CUDNN_GRAPH_BATCHNORM_TRAINING ||
        node->op_kind == NVK_CUDNN_GRAPH_BATCHNORM_BACKWARD) {
      status = nvk_cudnn_batchnorm_training_prepare(handle);
      if (status != CUDNN_STATUS_SUCCESS)
        return status;
    }
    if (node->op_kind == NVK_CUDNN_GRAPH_SDPA_BACKWARD) {
      status = nvk_cudnn_graph_sdpa_backward_prepare(handle, node->sdpa_bias.present,
                                                    node->sdpa_dbias.present, node->sdpa_dsink.present);
      if (status != CUDNN_STATUS_SUCCESS)
        return status;
    }
    if (node->op_kind == NVK_CUDNN_GRAPH_SDPA_FORWARD) {
      status = nvk_cudnn_graph_sdpa_forward_prepare(
          handle, node->sdpa_bias.present, node->sdpa_sink.present);
      if (status != CUDNN_STATUS_SUCCESS)
        return status;
    }
    if (node->op_kind == NVK_CUDNN_GRAPH_FEATURE_NORM_FORWARD) {
      status = nvk_cudnn_graph_norm_forward_prepare(handle);
      if (status != CUDNN_STATUS_SUCCESS)
        return status;
    }
    if (node->op_kind == NVK_CUDNN_GRAPH_FEATURE_NORM_BACKWARD) {
      status = nvk_cudnn_graph_norm_backward_prepare(handle);
      if (status != CUDNN_STATUS_SUCCESS)
        return status;
    }
    if (node->op_kind == NVK_CUDNN_GRAPH_RESAMPLE_FORWARD ||
        node->op_kind == NVK_CUDNN_GRAPH_RESAMPLE_BACKWARD) {
      cudnnDataType_t type = node->op_kind == NVK_CUDNN_GRAPH_RESAMPLE_FORWARD
          ? node->x.data_type : node->dx.data_type;
      status = nvk_cudnn_graph_resample_prepare(handle, type, node->resample.spatial_rank == 3);
      if (status != CUDNN_STATUS_SUCCESS)
        return status;
    }
    if (node->op_kind == NVK_CUDNN_GRAPH_MATMUL)
      needs_blas = true;
    if (node->op_kind == NVK_CUDNN_GRAPH_REDUCTION) {
      status = nvk_cudnn_reduce_graph_prepare(handle);
      if (status != CUDNN_STATUS_SUCCESS)
        return status;
    }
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
    return nvk_cudnn_execute_convolution(
        handle, prepared->x, prepared->w, prepared->y, prepared->convolution,
        resolve_tensor(bindings, binding_count, &node->x),
        resolve_tensor(bindings, binding_count, &node->w),
        resolve_tensor(bindings, binding_count, &node->y),
        alpha, beta, NVK_CUDNN_CONV_FORWARD);
  case NVK_CUDNN_GRAPH_CONVOLUTION_BACKWARD_DATA:
    return nvk_cudnn_execute_convolution(
        handle, prepared->dx, prepared->w, prepared->b, prepared->convolution,
        resolve_tensor(bindings, binding_count, &node->dx),
        resolve_tensor(bindings, binding_count, &node->w),
        resolve_tensor(bindings, binding_count, &node->b),
        alpha, beta, NVK_CUDNN_CONV_INPUT_GRADIENT);
  case NVK_CUDNN_GRAPH_CONVOLUTION_BACKWARD_FILTER:
    return nvk_cudnn_execute_convolution(
        handle, prepared->x, prepared->dw, prepared->b, prepared->convolution,
        resolve_tensor(bindings, binding_count, &node->x),
        resolve_tensor(bindings, binding_count, &node->dw),
        resolve_tensor(bindings, binding_count, &node->b),
        alpha, beta, NVK_CUDNN_CONV_FILTER_GRADIENT);
  case NVK_CUDNN_GRAPH_POINTWISE: {
    const nvk_cudnn_tensor_view *inputs[] = {&node->x, &node->b};
    uint64_t values[2] = {0};
    for (size_t i = 0; i < sizeof(inputs) / sizeof(inputs[0]); ++i) {
      if (inputs[i]->is_by_value) {
        const uint32_t *bits = resolve_host_scalar_bits(bindings, binding_count, inputs[i]);
        if (!bits)
          return CUDNN_STATUS_BAD_PARAM;
        values[i] = *bits;
      } else {
        values[i] = (uintptr_t)resolve_tensor(bindings, binding_count, inputs[i]);
      }
    }
    const uint64_t output = (uintptr_t)resolve_tensor(bindings, binding_count, &node->y);
    if (prepared->pointwise.predicate) {
      nvk_cudnn_pointwise_predicate_params p = prepared->pointwise.predicate_params;
      p.x = values[0];
      p.b = values[1];
      p.t = (uintptr_t)resolve_tensor(bindings, binding_count, &node->pointwise_t);
      p.z = output;
      return nvk_cudnn_pointwise_predicate_execute(&p, stream, &prepared->kernel);
    }
    nvk_cudnn_pointwise_params p = prepared->pointwise.params;
    p.x = values[0];
    p.b = values[1];
    p.z = output;
    return nvk_cudnn_pointwise_execute(&p, prepared->pointwise.strided, stream,
                                       &prepared->kernel);
  }
  case NVK_CUDNN_GRAPH_RNG: {
    nvk_cudnn_rng_bernoulli_params p = prepared->rng;
    if (!(p.flags & NVK_CUDNN_RNG_SEED_IMMEDIATE))
      p.seed = (uintptr_t)resolve_tensor(bindings, binding_count, &node->sdpa_dropout_seed);
    p.offset = (uintptr_t)resolve_tensor(bindings, binding_count, &node->sdpa_dropout_offset);
    p.y = (uintptr_t)resolve_tensor(bindings, binding_count, &node->y);
    return nvk_cudnn_rng_bernoulli_execute(&p, stream, &prepared->kernel);
  }
  case NVK_CUDNN_GRAPH_SOFTMAX_FORWARD:
    return execute_graph_softmax(handle, node, bindings, binding_count);
  case NVK_CUDNN_GRAPH_RESAMPLE_FORWARD:
  case NVK_CUDNN_GRAPH_RESAMPLE_BACKWARD:
    return execute_resample(handle, node, bindings, binding_count);
  case NVK_CUDNN_GRAPH_BATCHNORM_INFERENCE:
    return execute_batchnorm_inference(handle, node, bindings, binding_count);
  case NVK_CUDNN_GRAPH_BATCHNORM_TRAINING:
  case NVK_CUDNN_GRAPH_BATCHNORM_BACKWARD:
    return execute_batchnorm_training(handle, node, prepared, bindings, binding_count);
  case NVK_CUDNN_GRAPH_SDPA_BACKWARD:
    return nvk_cudnn_graph_sdpa_backward_launch(handle, &prepared->sdpa_backward);
  case NVK_CUDNN_GRAPH_SDPA_FORWARD: {
    const uint32_t rows = (uint32_t)(node->x.dimensions[0] * node->x.dimensions[1] *
                                     node->x.dimensions[2]);
    return nvk_cudnn_graph_sdpa_forward_launch(handle, &prepared->sdpa_forward, rows);
  }
  case NVK_CUDNN_GRAPH_FEATURE_NORM_FORWARD:
    return nvk_cudnn_graph_norm_forward_launch(handle,
                                               &prepared->norm_forward);
  case NVK_CUDNN_GRAPH_FEATURE_NORM_BACKWARD:
    return nvk_cudnn_graph_norm_backward_launch(handle,
                                                &prepared->norm_backward);
  case NVK_CUDNN_GRAPH_MATMUL:
    return execute_matmul(blas, node, &prepared->matmul, bindings,
                          binding_count);
  case NVK_CUDNN_GRAPH_REDUCTION:
    return nvk_cudnn_reduce_graph_launch(
        handle, node->reduction_operation, node->x.data_type, node->x.rank,
        node->x.dimensions, node->x.strides,
        node->y.dimensions, node->y.strides,
        node->x.storage_bytes, node->y.storage_bytes,
        resolve_tensor(bindings, binding_count, &node->x),
        resolve_tensor(bindings, binding_count, &node->y));
  default:
    return CUDNN_STATUS_NOT_SUPPORTED;
  }
}

static cudnnStatus_t get_graph_execution_view(
    cudnnHandle_t handle, cudnnBackendDescriptor_t plan,
    cudnnBackendDescriptor_t variant_pack, bool require_bindings,
    nvk_cudnn_graph_plan_view *view, graph_variant_pack *pack)
{
  cudnnStatus_t status = nvk_cudnn_plan_validate_handle(plan, handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  struct cudnnBackendDescriptorStruct *pack_entry = NULL;
  status = read_variant_pack(variant_pack, pack, &pack_entry);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (require_bindings && !pack->has_bindings)
    return CUDNN_STATUS_BAD_PARAM;
  status = nvk_cudnn_plan_get_view(plan, &pack->overrides, view);
  if (status == CUDNN_STATUS_SUCCESS && pack_entry->context != view->context) {
    nvk_cudnn_plan_release_view(view);
    return CUDNN_STATUS_BAD_PARAM_STREAM_MISMATCH;
  }
  return status;
}

static cudnnStatus_t nvk_cudnn_get_execution_plan_workspace_size_impl(
    cudnnHandle_t handle, cudnnBackendDescriptor_t execution_plan,
    cudnnBackendDescriptor_t variant_pack, size_t *workspace_size_out)
{
  if (!workspace_size_out)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  *workspace_size_out = 0;
  nvk_cudnn_graph_plan_view view;
  graph_variant_pack pack;
  cudnnStatus_t status = get_graph_execution_view(
      handle, execution_plan, variant_pack, false, &view, &pack);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (pack.has_bindings) {
    graph_tensor_binding *bindings = NULL;
    size_t binding_count = 0;
    status = collect_bindings(&view, &bindings, &binding_count);
    if (status == CUDNN_STATUS_SUCCESS)
      status = validate_uid_coverage(bindings, binding_count, &pack);
    free(bindings);
  }
  if (status == CUDNN_STATUS_SUCCESS)
    *workspace_size_out = view.workspace_size;
  nvk_cudnn_plan_release_view(&view);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetExecutionPlanWorkspaceSize(
    cudnnHandle_t handle, cudnnBackendDescriptor_t execution_plan,
    cudnnBackendDescriptor_t variant_pack, size_t *workspace_size_out)
{
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = nvk_cudnn_get_execution_plan_workspace_size_impl(
      handle, execution_plan, variant_pack, workspace_size_out);
  nvk_cudnn_error_record(status, "cudnnGetExecutionPlanWorkspaceSize", NULL);
  return status;
}

static cudnnStatus_t execute_graph_view(
    cudnnHandle_t handle, const nvk_cudnn_graph_plan_view *view,
    const graph_variant_pack *pack, cudaStream_t stream, bool modules_prepared,
    cublasHandle_t prepared_blas)
{
  graph_tensor_binding *bindings = NULL;
  size_t binding_count = 0;
  cudnnStatus_t status = collect_bindings(view, &bindings, &binding_count);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = validate_uid_coverage(bindings, binding_count, pack);
  if (status != CUDNN_STATUS_SUCCESS) {
    free(bindings);
    return status;
  }

  if (view->workspace_size != 0 &&
      (!pack->has_workspace || !pack->workspace)) {
    free(bindings);
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  }
  status = bind_and_validate_tensors(bindings, binding_count, pack,
                                     pack->workspace, view->workspace_size,
                                     view->context);
  if (status != CUDNN_STATUS_SUCCESS) {
    free(bindings);
    return status;
  }

  if (view->node_count > SIZE_MAX / sizeof(prepared_graph_node)) {
    free(bindings);
    return CUDNN_STATUS_NOT_SUPPORTED;
  }
  prepared_graph_node *prepared = calloc(view->node_count, sizeof(*prepared));
  if (!prepared) {
    free(bindings);
    return CUDNN_STATUS_INTERNAL_ERROR_HOST_ALLOCATION_FAILED;
  }

  cublasHandle_t blas = prepared_blas;
  if (!modules_prepared) {
    status = prepare_graph_modules(view, handle, &blas);
    if (status != CUDNN_STATUS_SUCCESS)
      goto cleanup;
  }
  for (size_t index = 0; index < view->node_count; ++index) {
    const nvk_cudnn_graph_node_view *node = &view->nodes[index];
    status = prepare_node(handle, node, view->cached_kernels, &prepared[index]);
    if (status != CUDNN_STATUS_SUCCESS)
      goto cleanup;
    if (node->epsilon.present) {
      float epsilon = resolve_host_scalar(bindings, binding_count, &node->epsilon);
      float momentum = node->momentum.present
          ? resolve_host_scalar(bindings, binding_count, &node->momentum) : 0.0f;
      if (!(epsilon >= 0.0f) || !isfinite(epsilon) ||
          !(momentum >= 0.0f && momentum <= 1.0f)) {
        status = CUDNN_STATUS_BAD_PARAM;
        goto cleanup;
      }
      prepared[index].epsilon = epsilon;
      prepared[index].momentum = momentum;
    }
    if (node->op_kind == NVK_CUDNN_GRAPH_SDPA_BACKWARD) {
      nvk_cudnn_sdpa_backward_sink_params *arguments = &prepared[index].sdpa_backward;
      status = prepare_sdpa_backward_arguments(node, bindings, binding_count,
                                                &arguments->base);
      if (status != CUDNN_STATUS_SUCCESS)
        goto cleanup;
      if (node->sdpa_dsink.present) {
        arguments->sink_address = (uintptr_t)resolve_tensor(bindings, binding_count, &node->sdpa_sink);
        arguments->sink_head_stride = (uint64_t)node->sdpa_sink.strides[1];
        arguments->dsink_address = (uintptr_t)resolve_tensor(bindings, binding_count, &node->sdpa_dsink);
        arguments->dsink_head_stride = (uint64_t)node->sdpa_dsink.strides[1];
        /* The explicit Frontend Composite graph reduces a positive product.
         * The native backward descriptor returns the softmax VJP. */
        arguments->dsink_scale = node->sdpa_composite_one.present ? 1.0f : -1.0f;
      }
    }
    if (node->op_kind == NVK_CUDNN_GRAPH_SDPA_FORWARD) {
      nvk_cudnn_sdpa_forward_sink_params *arguments = &prepared[index].sdpa_forward;
      status = prepare_sdpa_arguments(node, bindings, binding_count, &arguments->base.base);
      if (status != CUDNN_STATUS_SUCCESS)
        goto cleanup;
      prepare_sdpa_bias(&node->sdpa_bias, bindings, binding_count, &arguments->base.bias);
      arguments->sink_address = (uintptr_t)resolve_tensor(bindings, binding_count, &node->sdpa_sink);
      arguments->sink_head_stride = (uint64_t)node->sdpa_sink.strides[1];
    }
    if (node->op_kind == NVK_CUDNN_GRAPH_FEATURE_NORM_FORWARD) {
      status = prepare_norm_forward_arguments(
          node, bindings, binding_count, &prepared[index].norm_forward);
      if (status != CUDNN_STATUS_SUCCESS)
        goto cleanup;
      prepared[index].norm_forward.epsilon =
          (float)prepared[index].epsilon;
    }
    if (node->op_kind == NVK_CUDNN_GRAPH_FEATURE_NORM_BACKWARD) {
      status = prepare_norm_backward_arguments(
          node, bindings, binding_count, &prepared[index].norm_backward);
      if (status != CUDNN_STATUS_SUCCESS)
        goto cleanup;
    }
  }

  for (size_t index = 0; index < view->node_count; ++index) {
    const nvk_cudnn_graph_node_view *node = &view->nodes[index];
    status = execute_node(handle, node, &prepared[index], bindings,
                          binding_count, stream, blas);
    if (status != CUDNN_STATUS_SUCCESS)
      goto cleanup;
  }

cleanup:
  for (size_t index = 0; index < view->node_count; ++index)
    destroy_prepared_node(&prepared[index]);
  free(prepared);
  free(bindings);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnBackendExecute(
    cudnnHandle_t handle, cudnnBackendDescriptor_t execution_plan,
    cudnnBackendDescriptor_t variant_pack)
{
  NVK_CUDNN_API_GUARD();
  nvk_cudnn_graph_plan_view view;
  graph_variant_pack pack;
  cudnnStatus_t status = get_graph_execution_view(
      handle, execution_plan, variant_pack, true, &view, &pack);
  if (status == CUDNN_STATUS_SUCCESS) {
    cudaStream_t stream = NULL;
    status = cudnnGetStream(handle, &stream);
    if (status == CUDNN_STATUS_SUCCESS)
      status = execute_graph_view(handle, &view, &pack, stream, false, NULL);
    nvk_cudnn_plan_release_view(&view);
  }
  nvk_cudnn_error_record(status, "cudnnBackendExecute", NULL);
  return status;
}

static cudnnStatus_t graph_driver_status(CUresult result)
{
  if (result == CUDA_SUCCESS)
    return CUDNN_STATUS_SUCCESS;
  if (result == CUDA_ERROR_OUT_OF_MEMORY)
    return CUDNN_STATUS_ALLOC_FAILED;
  if (result == CUDA_ERROR_NOT_SUPPORTED || result == CUDA_ERROR_STREAM_CAPTURE_IMPLICIT)
    return CUDNN_STATUS_NOT_SUPPORTED_CUDA_GRAPH_NATIVE_API;
  if (result == CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE)
    return CUDNN_STATUS_BAD_PARAM_CUDA_GRAPH_MISMATCH;
  if (result == CUDA_ERROR_INVALID_VALUE)
    return CUDNN_STATUS_BAD_PARAM;
  return CUDNN_STATUS_EXECUTION_FAILED_CUDA_DRIVER;
}

static CUresult retain_execution_plan(void *plan)
{
  cudnnStatus_t status = nvk_cudnn_backend_retain_internal(
      (cudnnBackendDescriptor_t)plan,
      CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR);
  if (status == CUDNN_STATUS_SUCCESS)
    return CUDA_SUCCESS;
  if (status == CUDNN_STATUS_ALLOC_FAILED ||
      status == CUDNN_STATUS_INTERNAL_ERROR_HOST_ALLOCATION_FAILED)
    return CUDA_ERROR_OUT_OF_MEMORY;
  return CUDA_ERROR_INVALID_VALUE;
}

static void release_execution_plan(void *plan)
{
  nvk_cudnn_backend_release_internal(plan);
}

static cudnnStatus_t get_plan_graph_retention(
    cudnnBackendDescriptor_t plan, cudnnCudaGraphRetention_t *retention)
{
  if (!retention)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  const void *values = NULL;
  int64_t count = 0;
  cudnnStatus_t status = nvk_cudnn_backend_get_attribute_data(
      plan, CUDNN_ATTR_EXECUTION_PLAN_CUDA_GRAPH_RETENTION,
      CUDNN_TYPE_CUDA_GRAPH_RETENTION, &values, &count);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (!values || count != 1)
    return CUDNN_STATUS_BAD_PARAM;
  *retention = *(const cudnnCudaGraphRetention_t *)values;
  if (*retention != CUDNN_CUDA_GRAPH_RETENTION_PER_GRAPH &&
      *retention != CUDNN_CUDA_GRAPH_RETENTION_NONE)
    return CUDNN_STATUS_BAD_PARAM;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t capture_graph_plan(
    cudnnHandle_t handle, const nvk_cudnn_graph_plan_view *view,
    const graph_variant_pack *pack,
    cudaStream_t stream, CUgraph *captured)
{
  CUstream temporary = NULL;
  CUstream capture_stream = (CUstream)stream;
  cudnnStatus_t status = CUDNN_STATUS_SUCCESS;
  if (!capture_stream || capture_stream == CU_STREAM_LEGACY) {
    CUresult result = cuStreamCreate(&temporary, CU_STREAM_NON_BLOCKING);
    if (result != CUDA_SUCCESS)
      return graph_driver_status(result);
    capture_stream = temporary;
    status = cudnnSetStream(handle, (cudaStream_t)capture_stream);
    if (status != CUDNN_STATUS_SUCCESS) {
      (void)cuStreamDestroy_v2(temporary);
      return status;
    }
  }

  /* Resolve modules before entering capture. The execution path validates
   * the variant pack and all node arguments before recording work. */
  cublasHandle_t blas = NULL;
  status = prepare_graph_modules(view, handle, &blas);
  if (status == CUDNN_STATUS_SUCCESS) {
    CUresult result = cuStreamBeginCapture_v2(capture_stream, CU_STREAM_CAPTURE_MODE_RELAXED);
    status = graph_driver_status(result);
    if (status == CUDNN_STATUS_SUCCESS) {
      status = execute_graph_view(handle, view, pack, (cudaStream_t)capture_stream,
                                  true, blas);
      result = cuStreamEndCapture(capture_stream, captured);
      if (status == CUDNN_STATUS_SUCCESS)
        status = graph_driver_status(result);
    }
  }

  if (temporary) {
    cudnnStatus_t restore = cudnnSetStream(handle, stream);
    if (blas)
      (void)cublasSetStream_v2(blas, stream);
    CUresult release = cuStreamDestroy_v2(temporary);
    if (status == CUDNN_STATUS_SUCCESS)
      status = restore != CUDNN_STATUS_SUCCESS ? restore : graph_driver_status(release);
  }
  return status;
}

static cudnnStatus_t populate_or_update_cuda_graph(
    cudnnHandle_t handle, cudnnBackendDescriptor_t execution_plan,
    cudnnBackendDescriptor_t variant_pack, cudaGraph_t graph_handle,
    bool update_existing)
{
  if (!graph_handle)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;

  CUresult driver_result = nvk_cuda_graph_validate_replace(
      (CUgraph)graph_handle, update_existing, execution_plan);
  if (driver_result != CUDA_SUCCESS)
    return graph_driver_status(driver_result);

  cudaStream_t stream = NULL;
  cudnnStatus_t status = cudnnGetStream(handle, &stream);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;

  CUstreamCaptureStatus capture_status = CU_STREAM_CAPTURE_STATUS_NONE;
  driver_result = cuStreamGetCaptureInfo_v2(
      (CUstream)stream, &capture_status, NULL, NULL, NULL, NULL);
  if (driver_result != CUDA_SUCCESS)
    return graph_driver_status(driver_result);
  if (capture_status != CU_STREAM_CAPTURE_STATUS_NONE)
    return CUDNN_STATUS_NOT_SUPPORTED_CUDA_GRAPH_NATIVE_API;

  cudnnCudaGraphRetention_t retention;
  status = get_plan_graph_retention(execution_plan, &retention);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  void *owner = retention == CUDNN_CUDA_GRAPH_RETENTION_PER_GRAPH
                    ? (void *)execution_plan
                    : NULL;

  nvk_cudnn_graph_plan_view view;
  graph_variant_pack pack;
  status = get_graph_execution_view(
      handle, execution_plan, variant_pack, true, &view, &pack);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  CUgraph captured = NULL;
  status = capture_graph_plan(handle, &view, &pack, stream, &captured);
  nvk_cudnn_plan_release_view(&view);
  if (status != CUDNN_STATUS_SUCCESS) {
    if (captured)
      (void)cuGraphDestroy(captured);
    return status;
  }
  if (!captured)
    return CUDNN_STATUS_EXECUTION_FAILED_CUDA_DRIVER;

  driver_result = nvk_cuda_graph_replace(
      (CUgraph)graph_handle, captured, update_existing, execution_plan,
      owner, owner ? retain_execution_plan : NULL,
      owner ? release_execution_plan : NULL);
  if (driver_result != CUDA_SUCCESS) {
    (void)cuGraphDestroy(captured);
    return graph_driver_status(driver_result);
  }
  /* Populate transfers the captured nodes; update leaves the temporary graph
   * independent. In either case, destroying this now-empty/temporary graph
   * cannot change the committed target. */
  (void)cuGraphDestroy(captured);
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnBackendPopulateCudaGraph(
    cudnnHandle_t handle, cudnnBackendDescriptor_t executionPlan,
    cudnnBackendDescriptor_t variantPack, cudaGraph_t graph)
{
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = populate_or_update_cuda_graph(
      handle, executionPlan, variantPack, graph, false);
  nvk_cudnn_error_record(status, "cudnnBackendPopulateCudaGraph", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnBackendUpdateCudaGraph(
    cudnnHandle_t handle, cudnnBackendDescriptor_t executionPlan,
    cudnnBackendDescriptor_t variantPack, cudaGraph_t graph)
{
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = populate_or_update_cuda_graph(
      handle, executionPlan, variantPack, graph, true);
  nvk_cudnn_error_record(status, "cudnnBackendUpdateCudaGraph", NULL);
  return status;
}
