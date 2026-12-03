#define _DARWIN_C_SOURCE 1
#include "cuda_subset.h"
#include "cudnn_api_lock.h"
#include "include/cudnn_gnn_ops.h"
#include "cudnn_error_internal.h"
#include "kernels/cudnn/gnn_agg_simple_abi.h"

#include <dlfcn.h>
#include <limits.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define NVK_GNN_AGG_BLOCK_SIZE 128u
#define NVK_GNN_AGG_MAX_ELEMENTS UINT64_C(0x80000000)
#define NVK_GNN_AGG_KERNEL_ENV "NVK_CUDNN_GNN_AGG_SIMPLE_CUBIN"

typedef struct nvk_gnn_agg_module {
  CUcontext context;
  CUmodule module;
  CUfunction forward;
  CUfunction backward;
  struct nvk_gnn_agg_module *next;
} nvk_gnn_agg_module;

typedef struct nvk_gnn_agg_region {
  const void *pointer;
  size_t bytes;
} nvk_gnn_agg_region;

static pthread_mutex_t g_gnn_agg_lock = PTHREAD_MUTEX_INITIALIZER;
static nvk_gnn_agg_module *g_gnn_agg_modules;

static cudnnStatus_t gnn_map_driver_error(CUresult result) {
  switch (result) {
  case CUDA_SUCCESS:
    return CUDNN_STATUS_SUCCESS;
  case CUDA_ERROR_INVALID_VALUE:
  case CUDA_ERROR_INVALID_DEVICE:
  case CUDA_ERROR_NO_DEVICE:
    return CUDNN_STATUS_BAD_PARAM;
  case CUDA_ERROR_NOT_INITIALIZED:
  case CUDA_ERROR_DEINITIALIZED:
    return CUDNN_STATUS_NOT_INITIALIZED;
  case CUDA_ERROR_NOT_SUPPORTED:
    return CUDNN_STATUS_NOT_SUPPORTED;
  case CUDA_ERROR_OUT_OF_MEMORY:
    return CUDNN_STATUS_ALLOC_FAILED;
  default:
    return CUDNN_STATUS_INTERNAL_ERROR;
  }
}

static bool gnn_find_kernel_path(char *path, size_t capacity) {
  const char *override = getenv(NVK_GNN_AGG_KERNEL_ENV);
  if (override && *override) {
    if (strlen(override) >= capacity || access(override, R_OK) != 0)
      return false;
    const int length = snprintf(path, capacity, "%s", override);
    return length > 0 && (size_t)length < capacity;
  }

  static const char *const candidates[] = {
      "../kernels/cudnn/gnn_agg_simple_f32.sm_86.cubin",
      "../cuda/kernels/cudnn/gnn_agg_simple_f32.sm_86.cubin",
      "kernels/cudnn/gnn_agg_simple_f32.sm_86.cubin",
      "../share/nvk-cuda/kernels/cudnn/gnn_agg_simple_f32.sm_86.cubin"};
  Dl_info info;
  char library_path[PATH_MAX];
  if (dladdr((const void *)(uintptr_t)&cudnnGnnAggSimpleForward, &info) == 0 ||
      !info.dli_fname || strlen(info.dli_fname) >= sizeof(library_path))
    return false;
  memcpy(library_path, info.dli_fname, strlen(info.dli_fname) + 1u);
  char *slash = strrchr(library_path, '/');
  if (!slash)
    return false;
  *slash = '\0';
  for (size_t index = 0; index < sizeof(candidates) / sizeof(candidates[0]);
       ++index) {
    const int length = snprintf(path, capacity, "%s/%s", library_path,
                                candidates[index]);
    if (length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0)
      return true;
  }
  return false;
}

static cudnnStatus_t gnn_get_functions(CUcontext context, CUfunction *forward,
                                        CUfunction *backward) {
  if (!context || !forward || !backward)
    return CUDNN_STATUS_BAD_PARAM;
  pthread_mutex_lock(&g_gnn_agg_lock);
  for (nvk_gnn_agg_module *item = g_gnn_agg_modules; item; item = item->next) {
    if (item->context == context) {
      *forward = item->forward;
      *backward = item->backward;
      pthread_mutex_unlock(&g_gnn_agg_lock);
      return CUDNN_STATUS_SUCCESS;
    }
  }

  char path[PATH_MAX];
  if (!gnn_find_kernel_path(path, sizeof(path))) {
    pthread_mutex_unlock(&g_gnn_agg_lock);
    return CUDNN_STATUS_NOT_SUPPORTED_RUNTIME_PREREQUISITE_MISSING;
  }
  nvk_gnn_agg_module *item = calloc(1, sizeof(*item));
  if (!item) {
    pthread_mutex_unlock(&g_gnn_agg_lock);
    return CUDNN_STATUS_ALLOC_FAILED;
  }
  CUresult result = cuModuleLoad(&item->module, path);
  if (result == CUDA_SUCCESS)
    result = cuModuleGetFunction(&item->forward, item->module,
                                 "nvk_cudnn_gnn_agg_simple_forward_f32_v1");
  if (result == CUDA_SUCCESS)
    result = cuModuleGetFunction(&item->backward, item->module,
                                 "nvk_cudnn_gnn_agg_simple_backward_f32_v1");
  if (result != CUDA_SUCCESS) {
    if (item->module)
      (void)cuModuleUnload(item->module);
    free(item);
    pthread_mutex_unlock(&g_gnn_agg_lock);
    return gnn_map_driver_error(result);
  }
  item->context = context;
  item->next = g_gnn_agg_modules;
  g_gnn_agg_modules = item;
  *forward = item->forward;
  *backward = item->backward;
  pthread_mutex_unlock(&g_gnn_agg_lock);
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t gnn_validate_context(cudaStream_t stream,
                                          CUcontext *context,
                                          CUdevice *device) {
  CUresult result = cuInit(0);
  if (result != CUDA_SUCCESS)
    return gnn_map_driver_error(result);
  CUcontext current = NULL;
  result = cuCtxGetCurrent(&current);
  if (result != CUDA_SUCCESS)
    return gnn_map_driver_error(result);
  if (!current)
    return CUDNN_STATUS_NOT_INITIALIZED;
  if (stream) {
    CUcontext stream_context = NULL;
    result = cuStreamGetCtx((CUstream)stream, &stream_context);
    if (result != CUDA_SUCCESS)
      return CUDNN_STATUS_BAD_PARAM_STREAM_MISMATCH;
    if (stream_context != current)
      return CUDNN_STATUS_BAD_PARAM_STREAM_MISMATCH;
  }

  result = cuCtxGetDevice(device);
  int major = 0;
  int minor = 0;
  if (result == CUDA_SUCCESS)
    result = cuDeviceGetAttribute(&major,
                                  CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                                  *device);
  if (result == CUDA_SUCCESS)
    result = cuDeviceGetAttribute(&minor,
                                  CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                                  *device);
  if (result != CUDA_SUCCESS)
    return gnn_map_driver_error(result);
  /* The loaded implementation is a native sm_86 cubin, not PTX. Cubins are
   * forward compatible within the same compute-capability major, but not
   * backward compatible or portable across majors. */
  if (major != 8 || minor < 6)
    return CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH;
  *context = current;
  return CUDNN_STATUS_SUCCESS;
}

static bool gnn_checked_count(int64_t rows, int columns, uint64_t *elements,
                              size_t *bytes) {
  if (!elements || !bytes || rows < 0 || columns < 0)
    return false;
  const uint64_t row_count = (uint64_t)rows;
  const uint64_t column_count = (uint64_t)columns;
  if (column_count && row_count > NVK_GNN_AGG_MAX_ELEMENTS / column_count)
    return false;
  const uint64_t count = row_count * column_count;
  if (count > NVK_GNN_AGG_MAX_ELEMENTS || count > SIZE_MAX / sizeof(float))
    return false;
  *elements = count;
  *bytes = (size_t)count * sizeof(float);
  return true;
}

static bool gnn_checked_product(int64_t rows, uint64_t columns,
                                uint64_t *elements, size_t *bytes) {
  if (!elements || !bytes || rows < 0)
    return false;
  const uint64_t row_count = (uint64_t)rows;
  if (columns && row_count > NVK_GNN_AGG_MAX_ELEMENTS / columns)
    return false;
  const uint64_t count = row_count * columns;
  if (count > NVK_GNN_AGG_MAX_ELEMENTS || count > SIZE_MAX / sizeof(float))
    return false;
  *elements = count;
  *bytes = (size_t)count * sizeof(float);
  return true;
}

static bool gnn_checked_position_product(int64_t rows, uint64_t columns,
                                         size_t index_width,
                                         uint64_t *elements, size_t *bytes) {
  if (!elements || !bytes || rows < 0 || index_width == 0)
    return false;
  const uint64_t row_count = (uint64_t)rows;
  if (columns && row_count > NVK_GNN_AGG_MAX_ELEMENTS / columns)
    return false;
  const uint64_t count = row_count * columns;
  if (count > NVK_GNN_AGG_MAX_ELEMENTS || count > SIZE_MAX / index_width)
    return false;
  *elements = count;
  *bytes = (size_t)count * index_width;
  return true;
}

static cudnnStatus_t gnn_validate_device_region(
    const void *pointer, size_t bytes, size_t alignment, CUcontext context) {
  if (bytes == 0)
    return CUDNN_STATUS_SUCCESS;
  if (!pointer)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  if (((uintptr_t)pointer & (alignment - 1u)) != 0)
    return CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER;

  const CUdeviceptr address = (CUdeviceptr)(uintptr_t)pointer;
  CUdeviceptr allocation_base = 0;
  size_t allocation_size = 0;
  CUresult result = cuMemGetAddressRange_v2(&allocation_base, &allocation_size,
                                             address);
  if (result != CUDA_SUCCESS)
    return CUDNN_STATUS_BAD_PARAM;
  if (address < allocation_base)
    return CUDNN_STATUS_BAD_PARAM;
  const uint64_t offset = address - allocation_base;
  if (offset > allocation_size || bytes > allocation_size - (size_t)offset)
    return CUDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT;

  CUcontext allocation_context = NULL;
  result = cuPointerGetAttribute(&allocation_context,
                                CU_POINTER_ATTRIBUTE_CONTEXT, address);
  if (result != CUDA_SUCCESS || allocation_context != context)
    return CUDNN_STATUS_BAD_PARAM_STREAM_MISMATCH;
  return CUDNN_STATUS_SUCCESS;
}

static size_t gnn_index_width(cudnnDataType_t type) {
  if (type == CUDNN_DATA_INT32)
    return sizeof(int32_t);
  if (type == CUDNN_DATA_INT64)
    return sizeof(int64_t);
  return 0;
}

static cudnnStatus_t gnn_validate_graph(const cudnnGnnCscGraph_t *graph,
                                        size_t *index_width) {
  if (!graph || !index_width)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  if (graph->nSrcNodes < 0 || graph->nDstNodes < 0 || graph->nIndices < 0)
    return CUDNN_STATUS_BAD_PARAM;
  *index_width = gnn_index_width(graph->idxType);
  if (!*index_width)
    return CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
  if (graph->nDstNodes == 0 && graph->nIndices != 0)
    return CUDNN_STATUS_BAD_PARAM;
  if (graph->nDstNodes == INT64_MAX)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  if (!graph->cscOffsets || (graph->nIndices > 0 && !graph->cscIndices))
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  if (*index_width == sizeof(int32_t) &&
      (graph->nDstNodes > INT32_MAX || graph->nIndices > INT32_MAX))
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  /* Match the official cuDNN GNN backend contract: a graph with destination
   * nodes but no edges is not supported by the backend binding. */
  if (graph->nDstNodes > 0 && graph->nIndices == 0)
    return CUDNN_STATUS_NOT_SUPPORTED;
  return CUDNN_STATUS_SUCCESS;
}

static bool gnn_regions_overlap(nvk_gnn_agg_region left,
                                nvk_gnn_agg_region right) {
  if (!left.bytes || !right.bytes)
    return false;
  const uintptr_t left_begin = (uintptr_t)left.pointer;
  const uintptr_t right_begin = (uintptr_t)right.pointer;
  if (left.bytes > UINTPTR_MAX - left_begin ||
      right.bytes > UINTPTR_MAX - right_begin)
    return true;
  const uintptr_t left_end = left_begin + left.bytes;
  const uintptr_t right_end = right_begin + right.bytes;
  return left_begin < right_end && right_begin < left_end;
}

static bool gnn_write_overlaps_reads(nvk_gnn_agg_region write,
                                     const nvk_gnn_agg_region *reads,
                                     size_t read_count) {
  for (size_t index = 0; index < read_count; ++index)
    if (gnn_regions_overlap(write, reads[index]))
      return true;
  return false;
}

static cudnnStatus_t gnn_validate_common(
    const cudnnGnnCscGraph_t *graph, int node_feat_dim, int edge_feat_dim,
    int concat_feat_dim, cudnnDataType_t data_type, cudnnGnnAggOp_t agg_op,
    size_t *index_width, uint64_t *output_width, size_t *offsets_bytes,
    size_t *indices_bytes, size_t *map_bytes) {
  if (data_type != CUDNN_DATA_FLOAT)
    return CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
  if (agg_op != CUDNN_GNN_AGG_SUM && agg_op != CUDNN_GNN_AGG_MEAN &&
      agg_op != CUDNN_GNN_AGG_MAX && agg_op != CUDNN_GNN_AGG_MIN) {
    return CUDNN_STATUS_BAD_PARAM;
  }
  if (node_feat_dim < 0 || edge_feat_dim < 0 || concat_feat_dim < 0 ||
      (node_feat_dim == 0 && edge_feat_dim == 0))
    return CUDNN_STATUS_BAD_PARAM;
  cudnnStatus_t status = gnn_validate_graph(graph, index_width);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  *output_width = (uint64_t)node_feat_dim + (uint64_t)edge_feat_dim +
                  (uint64_t)concat_feat_dim;
  uint64_t count = 0;
  size_t bytes = 0;
  if (!gnn_checked_count(graph->nDstNodes, 1, &count, &bytes) ||
      count == UINT64_MAX || count + 1u > SIZE_MAX / *index_width)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  *offsets_bytes = (size_t)(count + 1u) * *index_width;
  if ((uint64_t)graph->nIndices > SIZE_MAX / *index_width)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  *indices_bytes = (size_t)graph->nIndices * *index_width;
  *map_bytes = graph->mapCscToCoo ? *indices_bytes : 0u;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t gnn_validate_graph_regions(
    const cudnnGnnCscGraph_t *graph, size_t index_width,
    size_t offsets_bytes, size_t indices_bytes, size_t map_bytes,
    CUcontext context) {
  cudnnStatus_t status = gnn_validate_device_region(
      graph->cscOffsets, offsets_bytes, index_width, context);
  if (status == CUDNN_STATUS_SUCCESS && indices_bytes)
    status = gnn_validate_device_region(graph->cscIndices, indices_bytes,
                                        index_width, context);
  if (status == CUDNN_STATUS_SUCCESS && map_bytes)
    status = gnn_validate_device_region(graph->mapCscToCoo, map_bytes,
                                        index_width, context);
  return status;
}

static cudnnStatus_t gnn_validate_feature_pointer(
    const void *pointer, uint64_t elements, size_t bytes, CUcontext context) {
  if (elements == 0)
    return CUDNN_STATUS_SUCCESS;
  return gnn_validate_device_region(pointer, bytes, sizeof(float), context);
}

static cudnnStatus_t gnn_validate_write_pointer(
    void *pointer, uint64_t elements, size_t bytes, CUcontext context) {
  if (elements == 0)
    return CUDNN_STATUS_SUCCESS;
  return gnn_validate_device_region(pointer, bytes, sizeof(float), context);
}

static cudnnStatus_t gnn_launch(CUfunction function, cudaStream_t stream,
                                const nvk_cudnn_gnn_agg_params *params,
                                uint64_t work_items, CUdevice device) {
  if (work_items == 0)
    return CUDNN_STATUS_SUCCESS;
  if (!function || !params)
    return CUDNN_STATUS_INTERNAL_ERROR;
  int max_grid_x = 0;
  int max_threads_per_block = 0;
  CUresult result = cuDeviceGetAttribute(
      &max_grid_x, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, device);
  if (result == CUDA_SUCCESS)
    result = cuDeviceGetAttribute(
        &max_threads_per_block, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
        device);
  if (result != CUDA_SUCCESS)
    return gnn_map_driver_error(result);
  if (max_grid_x <= 0 || max_threads_per_block < (int)NVK_GNN_AGG_BLOCK_SIZE)
    return CUDNN_STATUS_NOT_SUPPORTED;

  uint64_t blocks =
      (work_items + NVK_GNN_AGG_BLOCK_SIZE - 1u) / NVK_GNN_AGG_BLOCK_SIZE;
  if (blocks > (uint64_t)max_grid_x)
    blocks = (uint64_t)max_grid_x;
  void *kernel_params[] = {(void *)params};
  result = cuLaunchKernel(function, (unsigned int)blocks, 1, 1,
                          NVK_GNN_AGG_BLOCK_SIZE, 1, 1, 0,
                          (CUstream)stream, kernel_params, NULL);
  return gnn_map_driver_error(result);
}

static cudnnStatus_t gnn_forward_impl(
    cudaStream_t stream, const cudnnGnnCscGraph_t *graph,
    const void *node_features, const void *edge_features,
    const void *concat_features, void *output, void *out_positions,
    int node_feat_dim, int edge_feat_dim, int concat_feat_dim,
    cudnnDataType_t data_type, cudnnGnnAggOp_t agg_op) {
  size_t index_width = 0;
  uint64_t output_width = 0;
  size_t offsets_bytes = 0;
  size_t indices_bytes = 0;
  size_t map_bytes = 0;
  cudnnStatus_t status = gnn_validate_common(
      graph, node_feat_dim, edge_feat_dim, concat_feat_dim, data_type, agg_op,
      &index_width, &output_width, &offsets_bytes, &indices_bytes, &map_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if ((node_feat_dim == 0) != (node_features == NULL) ||
      (edge_feat_dim == 0) != (edge_features == NULL) ||
      (concat_feat_dim == 0) != (concat_features == NULL))
    return CUDNN_STATUS_BAD_PARAM;
  const bool is_max_min = agg_op == CUDNN_GNN_AGG_MAX ||
                          agg_op == CUDNN_GNN_AGG_MIN;
  const uint64_t reduce_width = (uint64_t)node_feat_dim +
                                (uint64_t)edge_feat_dim;
  uint64_t position_elements = 0;
  size_t position_bytes = 0;
  if (!gnn_checked_position_product(graph->nDstNodes, reduce_width,
                                    index_width, &position_elements,
                                    &position_bytes))
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  if (!is_max_min)
    position_bytes = 0;
  if ((!is_max_min && out_positions) ||
      (is_max_min && position_elements != 0 && !out_positions))
    return CUDNN_STATUS_BAD_PARAM;

  uint64_t node_elements = 0, edge_elements = 0, concat_elements = 0;
  uint64_t output_elements = 0;
  size_t node_bytes = 0, edge_bytes = 0, concat_bytes = 0, output_bytes = 0;
  if (!gnn_checked_count(graph->nSrcNodes, node_feat_dim, &node_elements,
                         &node_bytes) ||
      !gnn_checked_count(graph->nIndices, edge_feat_dim, &edge_elements,
                         &edge_bytes) ||
      !gnn_checked_count(graph->nDstNodes, concat_feat_dim, &concat_elements,
                         &concat_bytes) ||
      !gnn_checked_product(graph->nDstNodes, output_width,
                           &output_elements, &output_bytes))
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;

  CUcontext context = NULL;
  CUdevice device = 0;
  status = gnn_validate_context(stream, &context, &device);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = gnn_validate_graph_regions(graph, index_width, offsets_bytes,
                                      indices_bytes, map_bytes, context);
  if (status == CUDNN_STATUS_SUCCESS)
    status = gnn_validate_feature_pointer(node_features, node_elements,
                                          node_bytes, context);
  if (status == CUDNN_STATUS_SUCCESS)
    status = gnn_validate_feature_pointer(edge_features, edge_elements,
                                          edge_bytes, context);
  if (status == CUDNN_STATUS_SUCCESS)
    status = gnn_validate_feature_pointer(concat_features, concat_elements,
                                          concat_bytes, context);
  if (status == CUDNN_STATUS_SUCCESS)
    status = gnn_validate_write_pointer(output, output_elements, output_bytes,
                                        context);
  if (status == CUDNN_STATUS_SUCCESS && position_bytes)
    status = gnn_validate_device_region(out_positions, position_bytes,
                                       index_width, context);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;

  const nvk_gnn_agg_region reads[] = {
      {graph->cscOffsets, offsets_bytes},
      {graph->cscIndices, indices_bytes},
      {graph->mapCscToCoo, map_bytes},
      {node_features, node_bytes},
      {edge_features, edge_bytes},
      {concat_features, concat_bytes}};
  if (gnn_write_overlaps_reads((nvk_gnn_agg_region){output, output_bytes},
                               reads, sizeof(reads) / sizeof(reads[0])))
    return CUDNN_STATUS_BAD_PARAM;
  if (gnn_regions_overlap((nvk_gnn_agg_region){output, output_bytes},
                          (nvk_gnn_agg_region){out_positions,
                                               position_bytes}) ||
      gnn_write_overlaps_reads(
          (nvk_gnn_agg_region){out_positions, position_bytes}, reads,
          sizeof(reads) / sizeof(reads[0])))
    return CUDNN_STATUS_BAD_PARAM;
  if (graph->nDstNodes == 0)
    return CUDNN_STATUS_SUCCESS;

  CUfunction forward = NULL;
  CUfunction backward = NULL;
  status = gnn_get_functions(context, &forward, &backward);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  (void)backward;
  const nvk_cudnn_gnn_agg_params params = {
      .offsets = (uint64_t)(uintptr_t)graph->cscOffsets,
      .indices = (uint64_t)(uintptr_t)graph->cscIndices,
      .map_csc_to_coo = (uint64_t)(uintptr_t)graph->mapCscToCoo,
      .node_features = (uint64_t)(uintptr_t)node_features,
      .edge_features = (uint64_t)(uintptr_t)edge_features,
      .concat_features = (uint64_t)(uintptr_t)concat_features,
      .output = (uint64_t)(uintptr_t)output,
      .out_positions = (uint64_t)(uintptr_t)out_positions,
      .n_src_nodes = graph->nSrcNodes,
      .n_dst_nodes = graph->nDstNodes,
      .n_indices = graph->nIndices,
      .node_feat_dim = (uint32_t)node_feat_dim,
      .edge_feat_dim = (uint32_t)edge_feat_dim,
      .concat_feat_dim = (uint32_t)concat_feat_dim,
      .index_width = (uint32_t)index_width,
      .aggregation = (uint32_t)agg_op,
      .operation = NVK_CUDNN_GNN_AGG_FORWARD};
  return gnn_launch(forward, stream, &params, output_elements, device);
}

static cudnnStatus_t gnn_backward_impl(
    cudaStream_t stream, const cudnnGnnCscGraph_t *graph,
    const void *grad_output, const void *out_positions,
    void *grad_node_features, void *grad_edge_features,
    void *grad_concat_features, int node_feat_dim, int edge_feat_dim,
    int concat_feat_dim, cudnnDataType_t data_type, cudnnGnnAggOp_t agg_op) {
  size_t index_width = 0;
  uint64_t output_width = 0;
  size_t offsets_bytes = 0;
  size_t indices_bytes = 0;
  size_t map_bytes = 0;
  cudnnStatus_t status = gnn_validate_common(
      graph, node_feat_dim, edge_feat_dim, concat_feat_dim, data_type, agg_op,
      &index_width, &output_width, &offsets_bytes, &indices_bytes, &map_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if ((node_feat_dim == 0) != (grad_node_features == NULL) ||
      (edge_feat_dim == 0) != (grad_edge_features == NULL) ||
      (concat_feat_dim == 0) != (grad_concat_features == NULL))
    return CUDNN_STATUS_BAD_PARAM;
  const bool is_max_min = agg_op == CUDNN_GNN_AGG_MAX ||
                          agg_op == CUDNN_GNN_AGG_MIN;
  const uint64_t reduce_width = (uint64_t)node_feat_dim +
                                (uint64_t)edge_feat_dim;
  uint64_t position_elements = 0;
  size_t position_bytes = 0;
  if (!gnn_checked_position_product(graph->nDstNodes, reduce_width,
                                    index_width, &position_elements,
                                    &position_bytes))
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  if (!is_max_min)
    position_bytes = 0;
  if ((!is_max_min && out_positions) ||
      (is_max_min && position_elements != 0 && !out_positions))
    return CUDNN_STATUS_BAD_PARAM;

  uint64_t node_elements = 0, edge_elements = 0, concat_elements = 0;
  uint64_t output_elements = 0, edge_tasks = 0;
  uint64_t concat_tasks = 0;
  size_t node_bytes = 0, edge_bytes = 0, concat_bytes = 0, output_bytes = 0;
  if (!gnn_checked_count(graph->nSrcNodes, node_feat_dim, &node_elements,
                         &node_bytes) ||
      !gnn_checked_count(graph->nIndices, edge_feat_dim, &edge_elements,
                         &edge_bytes) ||
      !gnn_checked_count(graph->nDstNodes, concat_feat_dim, &concat_elements,
                         &concat_bytes) ||
      !gnn_checked_product(graph->nDstNodes, output_width,
                           &output_elements, &output_bytes))
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  uint64_t aggregation_tasks = position_elements;
  if (!is_max_min) {
    if (reduce_width &&
        (uint64_t)graph->nIndices > NVK_GNN_AGG_MAX_ELEMENTS / reduce_width)
      return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    edge_tasks = (uint64_t)graph->nIndices * reduce_width;
    aggregation_tasks = edge_tasks;
  }
  if (concat_elements > NVK_GNN_AGG_MAX_ELEMENTS ||
      aggregation_tasks > NVK_GNN_AGG_MAX_ELEMENTS - concat_elements)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  concat_tasks = concat_elements;

  CUcontext context = NULL;
  CUdevice device = 0;
  status = gnn_validate_context(stream, &context, &device);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = gnn_validate_graph_regions(graph, index_width, offsets_bytes,
                                      indices_bytes, map_bytes, context);
  if (status == CUDNN_STATUS_SUCCESS)
    status = gnn_validate_feature_pointer(grad_output, output_elements,
                                          output_bytes, context);
  if (status == CUDNN_STATUS_SUCCESS && position_bytes)
    status = gnn_validate_device_region(out_positions, position_bytes,
                                        index_width, context);
  if (status == CUDNN_STATUS_SUCCESS)
    status = gnn_validate_write_pointer(grad_node_features, node_elements,
                                        node_bytes, context);
  if (status == CUDNN_STATUS_SUCCESS)
    status = gnn_validate_write_pointer(grad_edge_features, edge_elements,
                                        edge_bytes, context);
  if (status == CUDNN_STATUS_SUCCESS)
    status = gnn_validate_write_pointer(grad_concat_features, concat_elements,
                                        concat_bytes, context);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;

  const nvk_gnn_agg_region reads[] = {
      {graph->cscOffsets, offsets_bytes},
      {graph->cscIndices, indices_bytes},
      {graph->mapCscToCoo, map_bytes},
      {grad_output, output_bytes},
      {out_positions, position_bytes}};
  const nvk_gnn_agg_region writes[] = {
      {grad_node_features, node_bytes},
      {grad_edge_features, edge_bytes},
      {grad_concat_features, concat_bytes}};
  for (size_t index = 0; index < sizeof(writes) / sizeof(writes[0]); ++index) {
    if (gnn_write_overlaps_reads(writes[index], reads,
                                 sizeof(reads) / sizeof(reads[0])))
      return CUDNN_STATUS_BAD_PARAM;
    for (size_t other = index + 1u;
         other < sizeof(writes) / sizeof(writes[0]); ++other)
      if (gnn_regions_overlap(writes[index], writes[other]))
        return CUDNN_STATUS_BAD_PARAM;
  }
  if (graph->nDstNodes == 0)
    return CUDNN_STATUS_SUCCESS;

  CUfunction forward = NULL;
  CUfunction backward = NULL;
  status = gnn_get_functions(context, &forward, &backward);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  (void)forward;
  const nvk_cudnn_gnn_agg_params params = {
      .offsets = (uint64_t)(uintptr_t)graph->cscOffsets,
      .indices = (uint64_t)(uintptr_t)graph->cscIndices,
      .map_csc_to_coo = (uint64_t)(uintptr_t)graph->mapCscToCoo,
      .out_positions = (uint64_t)(uintptr_t)out_positions,
      .grad_output = (uint64_t)(uintptr_t)grad_output,
      .grad_node_features = (uint64_t)(uintptr_t)grad_node_features,
      .grad_edge_features = (uint64_t)(uintptr_t)grad_edge_features,
      .grad_concat_features = (uint64_t)(uintptr_t)grad_concat_features,
      .n_src_nodes = graph->nSrcNodes,
      .n_dst_nodes = graph->nDstNodes,
      .n_indices = graph->nIndices,
      .node_feat_dim = (uint32_t)node_feat_dim,
      .edge_feat_dim = (uint32_t)edge_feat_dim,
      .concat_feat_dim = (uint32_t)concat_feat_dim,
      .index_width = (uint32_t)index_width,
      .aggregation = (uint32_t)agg_op,
      .operation = NVK_CUDNN_GNN_AGG_BACKWARD};
  return gnn_launch(backward, stream, &params,
                    aggregation_tasks + concat_tasks, device);
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGnnAggSimpleForward(
    cudaStream_t stream, const cudnnGnnCscGraph_t *graph,
    const void *nodeFeatures, const void *edgeFeatures,
    const void *concatFeatures, void *output, void *outPositions,
    int nodeFeatDim, int edgeFeatDim, int concatFeatDim,
    cudnnDataType_t dataType, cudnnGnnAggOp_t aggOp) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = gnn_forward_impl(
      stream, graph, nodeFeatures, edgeFeatures, concatFeatures, output,
      outPositions, nodeFeatDim, edgeFeatDim, concatFeatDim, dataType, aggOp);
  nvk_cudnn_error_record(status, "cudnnGnnAggSimpleForward", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGnnAggSimpleBackward(
    cudaStream_t stream, const cudnnGnnCscGraph_t *graph,
    const void *gradOutput, const void *outPositions,
    void *gradNodeFeatures, void *gradEdgeFeatures,
    void *gradConcatFeatures, int nodeFeatDim, int edgeFeatDim,
    int concatFeatDim, cudnnDataType_t dataType, cudnnGnnAggOp_t aggOp) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = gnn_backward_impl(
      stream, graph, gradOutput, outPositions, gradNodeFeatures,
      gradEdgeFeatures, gradConcatFeatures, nodeFeatDim, edgeFeatDim,
      concatFeatDim, dataType, aggOp);
  nvk_cudnn_error_record(status, "cudnnGnnAggSimpleBackward", NULL);
  return status;
}
