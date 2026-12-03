#define _DARWIN_C_SOURCE 1
#include "cuda_subset.h"
#include "cudnn_api_lock.h"
#include "include/cudnn_gnn_mha_gat_backward.h"
#include "cudnn_error_internal.h"
#include "kernels/cudnn/gnn_mha_gat_backward_f32_abi.h"

#include <dlfcn.h>
#include <limits.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define GATB_MAX_ELEMENTS UINT64_C(0x80000000)
#define GATB_KERNEL_ENV "NVK_CUDNN_GNN_MHA_GAT_BWD_CUBIN"

typedef struct nvk_gatb_module {
  CUcontext context;
  CUmodule module;
  CUfunction zero;
  CUfunction scores;
  CUfunction features;
  CUfunction reduce_source;
  CUfunction reduce_weights;
  struct nvk_gatb_module *next;
} nvk_gatb_module;

typedef struct {
  const void *pointer;
  size_t bytes;
} nvk_gatb_region;

static pthread_mutex_t g_gatb_lock = PTHREAD_MUTEX_INITIALIZER;
static nvk_gatb_module *g_gatb_modules;

static cudnnStatus_t gatb_map_driver_error(CUresult result) {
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

static bool gatb_find_kernel_path(char *path, size_t capacity) {
  const char *override = getenv(GATB_KERNEL_ENV);
  if (override && *override) {
    if (strlen(override) >= capacity || access(override, R_OK) != 0)
      return false;
    const int length = snprintf(path, capacity, "%s", override);
    return length > 0 && (size_t)length < capacity;
  }

  static const char *const candidates[] = {
      "../kernels/cudnn/gnn_mha_gat_backward_f32.sm_86.cubin",
      "../cuda/kernels/cudnn/gnn_mha_gat_backward_f32.sm_86.cubin",
      "kernels/cudnn/gnn_mha_gat_backward_f32.sm_86.cubin",
      "../share/nvk-cuda/kernels/cudnn/gnn_mha_gat_backward_f32.sm_86.cubin"};
  Dl_info info;
  char library_path[PATH_MAX];
  if (dladdr((const void *)(uintptr_t)&cudnnGnnMhaGatBackward, &info) == 0 ||
      !info.dli_fname || strlen(info.dli_fname) >= sizeof(library_path))
    return false;
  memcpy(library_path, info.dli_fname, strlen(info.dli_fname) + 1u);
  char *slash = strrchr(library_path, '/');
  if (!slash)
    return false;
  *slash = '\0';
  for (size_t index = 0; index < sizeof(candidates) / sizeof(candidates[0]);
       ++index) {
    const int length =
        snprintf(path, capacity, "%s/%s", library_path, candidates[index]);
    if (length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0)
      return true;
  }
  return false;
}

static cudnnStatus_t gatb_get_functions(
    CUcontext context, CUfunction *zero, CUfunction *scores,
    CUfunction *features, CUfunction *reduce_source,
    CUfunction *reduce_weights) {
  if (!context || !zero || !scores || !features || !reduce_source ||
      !reduce_weights)
    return CUDNN_STATUS_BAD_PARAM;
  pthread_mutex_lock(&g_gatb_lock);
  for (nvk_gatb_module *item = g_gatb_modules; item; item = item->next) {
    if (item->context == context) {
      *zero = item->zero;
      *scores = item->scores;
      *features = item->features;
      *reduce_source = item->reduce_source;
      *reduce_weights = item->reduce_weights;
      pthread_mutex_unlock(&g_gatb_lock);
      return CUDNN_STATUS_SUCCESS;
    }
  }

  char path[PATH_MAX];
  if (!gatb_find_kernel_path(path, sizeof(path))) {
    pthread_mutex_unlock(&g_gatb_lock);
    return CUDNN_STATUS_NOT_SUPPORTED_RUNTIME_PREREQUISITE_MISSING;
  }
  nvk_gatb_module *item = calloc(1, sizeof(*item));
  if (!item) {
    pthread_mutex_unlock(&g_gatb_lock);
    return CUDNN_STATUS_ALLOC_FAILED;
  }
  CUresult result = cuModuleLoad(&item->module, path);
  if (result == CUDA_SUCCESS)
    result = cuModuleGetFunction(&item->zero, item->module,
                                 "nvk_cudnn_gnn_mha_gat_backward_zero_f32_v1");
  if (result == CUDA_SUCCESS)
    result = cuModuleGetFunction(
        &item->scores, item->module,
        "nvk_cudnn_gnn_mha_gat_backward_scores_f32_v1");
  if (result == CUDA_SUCCESS)
    result = cuModuleGetFunction(
        &item->features, item->module,
        "nvk_cudnn_gnn_mha_gat_backward_features_f32_v1");
  if (result == CUDA_SUCCESS)
    result = cuModuleGetFunction(
        &item->reduce_source, item->module,
        "nvk_cudnn_gnn_mha_gat_backward_reduce_source_f32_v1");
  if (result == CUDA_SUCCESS)
    result = cuModuleGetFunction(
        &item->reduce_weights, item->module,
        "nvk_cudnn_gnn_mha_gat_backward_reduce_weights_f32_v1");
  if (result != CUDA_SUCCESS) {
    if (item->module)
      (void)cuModuleUnload(item->module);
    free(item);
    pthread_mutex_unlock(&g_gatb_lock);
    return gatb_map_driver_error(result);
  }
  item->context = context;
  item->next = g_gatb_modules;
  g_gatb_modules = item;
  *zero = item->zero;
  *scores = item->scores;
  *features = item->features;
  *reduce_source = item->reduce_source;
  *reduce_weights = item->reduce_weights;
  pthread_mutex_unlock(&g_gatb_lock);
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t gatb_validate_context(cudaStream_t stream,
                                           CUcontext *context,
                                           CUdevice *device) {
  CUresult result = cuInit(0);
  if (result != CUDA_SUCCESS)
    return gatb_map_driver_error(result);
  CUcontext current = NULL;
  result = cuCtxGetCurrent(&current);
  if (result != CUDA_SUCCESS)
    return gatb_map_driver_error(result);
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
    return gatb_map_driver_error(result);
  if (major != 8 || minor < 6)
    return CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH;
  *context = current;
  return CUDNN_STATUS_SUCCESS;
}

static size_t gatb_index_width(cudnnDataType_t type) {
  if (type == CUDNN_DATA_INT32)
    return sizeof(int32_t);
  if (type == CUDNN_DATA_INT64)
    return sizeof(int64_t);
  return 0;
}

static bool gatb_checked_count(int64_t rows, uint64_t columns,
                               uint64_t *elements, size_t *bytes) {
  if (!elements || !bytes || rows < 0)
    return false;
  const uint64_t row_count = (uint64_t)rows;
  if (columns && row_count > GATB_MAX_ELEMENTS / columns)
    return false;
  const uint64_t count = row_count * columns;
  if (count > GATB_MAX_ELEMENTS || count > SIZE_MAX / sizeof(float))
    return false;
  *elements = count;
  *bytes = (size_t)count * sizeof(float);
  return true;
}

static bool gatb_regions_overlap(nvk_gatb_region left,
                                 nvk_gatb_region right) {
  if (!left.bytes || !right.bytes)
    return false;
  const uintptr_t left_begin = (uintptr_t)left.pointer;
  const uintptr_t right_begin = (uintptr_t)right.pointer;
  if (left.bytes > UINTPTR_MAX - left_begin ||
      right.bytes > UINTPTR_MAX - right_begin)
    return true;
  return left_begin < right_begin + right.bytes &&
         right_begin < left_begin + left.bytes;
}

static cudnnStatus_t gatb_validate_device_region(const void *pointer,
                                                  size_t bytes,
                                                  size_t alignment,
                                                  CUcontext context) {
  if (bytes == 0)
    return CUDNN_STATUS_SUCCESS;
  if (!pointer)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  if (((uintptr_t)pointer & (alignment - 1u)) != 0)
    return CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER;
  const CUdeviceptr address = (CUdeviceptr)(uintptr_t)pointer;
  CUdeviceptr allocation_base = 0;
  size_t allocation_size = 0;
  CUresult result = cuMemGetAddressRange_v2(&allocation_base,
                                             &allocation_size, address);
  if (result != CUDA_SUCCESS || address < allocation_base)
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

static cudnnStatus_t gatb_validate(
    const cudnnGnnCscGraph_t *graph, const void *grad_out,
    const void *src_features, const void *dst_features,
    const void *edge_features, const void *attn_weights,
    const void *sm_scores, const float *dropout_mask,
    const float *grad_attention, void *grad_src_features,
    void *grad_dst_features, void *grad_edge_features, void *grad_weights,
    void *grad_sm_scores, void *grad_wspace_feat,
    void *grad_wspace_weights, int dim_node, int dim_edge,
    const cudnnGnnMhaParams_t *params, cudnnDataType_t data_type,
    cudnnDataType_t grad_data_type, cudnnDataType_t grad_weight_type,
    size_t *index_width, bool *deterministic,
    nvk_cudnn_gnn_mha_gat_backward_params *kernel_params,
    uint64_t *score_tasks, uint64_t *feature_tasks,
    uint64_t *source_reduce_tasks, uint64_t *weight_reduce_tasks,
    size_t *offsets_bytes, size_t *indices_bytes, size_t *map_bytes,
    size_t *rev_offsets_bytes, size_t *rev_map_bytes, size_t *grad_out_bytes,
    size_t *src_bytes, size_t *dst_bytes, size_t *edge_bytes,
    size_t *weights_bytes, size_t *scores_bytes, size_t *dropout_bytes,
    size_t *grad_src_bytes, size_t *grad_dst_bytes, size_t *grad_edge_bytes,
    size_t *grad_weights_bytes, size_t *grad_scores_bytes,
    size_t *workspace_feat_bytes, size_t *workspace_weights_bytes) {
  if (!graph || !params || !index_width || !deterministic ||
      !kernel_params || !score_tasks || !feature_tasks ||
      !source_reduce_tasks || !weight_reduce_tasks || !offsets_bytes ||
      !indices_bytes || !map_bytes || !rev_offsets_bytes || !rev_map_bytes ||
      !grad_out_bytes || !src_bytes || !dst_bytes || !edge_bytes ||
      !weights_bytes || !scores_bytes || !dropout_bytes || !grad_src_bytes ||
      !grad_dst_bytes || !grad_edge_bytes || !grad_weights_bytes ||
      !grad_scores_bytes || !workspace_feat_bytes || !workspace_weights_bytes)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  if (data_type != CUDNN_DATA_FLOAT || grad_data_type != CUDNN_DATA_FLOAT ||
      grad_weight_type != CUDNN_DATA_FLOAT)
    return CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
  if (graph->nSrcNodes < 0 || graph->nDstNodes < 0 || graph->nIndices < 0 ||
      graph->nDstNodes == INT64_MAX ||
      (graph->nDstNodes == 0 && graph->nIndices != 0))
    return CUDNN_STATUS_BAD_PARAM;
  *index_width = gatb_index_width(graph->idxType);
  if (!*index_width)
    return CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
  if (*index_width == sizeof(int32_t) &&
      (graph->nSrcNodes > INT32_MAX || graph->nDstNodes > INT32_MAX ||
       graph->nIndices > INT32_MAX))
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  if (graph->nDstNodes > 0 && graph->nIndices == 0)
    return CUDNN_STATUS_NOT_SUPPORTED;
  if (!graph->cscOffsets || (graph->nIndices > 0 && !graph->cscIndices))
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  if (dim_node <= 0 || dim_edge < 0 || params->numHeads <= 0 ||
      dim_node % params->numHeads != 0 ||
      dim_edge % params->numHeads != 0 ||
      (params->concatHeads != 0 && params->concatHeads != 1) ||
      params->activation < CUDNN_GNN_ACT_LINEAR ||
      params->activation > CUDNN_GNN_ACT_LEAKY_RELU ||
      (params->activation == CUDNN_GNN_ACT_LEAKY_RELU &&
       !(params->activationAlpha > 0.0f)))
    return CUDNN_STATUS_BAD_PARAM;
  if ((dim_edge == 0) != (edge_features == NULL) ||
      (dim_edge == 0) != (grad_edge_features == NULL) || !attn_weights)
    return CUDNN_STATUS_BAD_PARAM;
  if ((grad_wspace_feat == NULL) != (grad_wspace_weights == NULL))
    return CUDNN_STATUS_BAD_PARAM;
  *deterministic = grad_wspace_feat != NULL;
  if (*deterministic &&
      (!graph->cscRevOffsets || !graph->mapRevToCoo))
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  if (grad_src_features == grad_dst_features &&
      graph->nSrcNodes != graph->nDstNodes)
    return CUDNN_STATUS_BAD_PARAM;

  const uint32_t dim_head = (uint32_t)(dim_node / params->numHeads);
  const uint32_t output_width =
      params->concatHeads ? (uint32_t)dim_node : dim_head;
  const uint64_t weight_count_wide =
      2u * (uint64_t)(uint32_t)dim_node + (uint64_t)(uint32_t)dim_edge;
  if (weight_count_wide > UINT32_MAX ||
      weight_count_wide > GATB_MAX_ELEMENTS)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  const uint32_t weight_count = (uint32_t)weight_count_wide;
  uint64_t element_count = 0;
  size_t ignored_bytes = 0;
  if (!gatb_checked_count(graph->nDstNodes, 1, &element_count,
                          &ignored_bytes) ||
      element_count == UINT64_MAX ||
      element_count + 1u > SIZE_MAX / *index_width)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  *offsets_bytes = (size_t)(element_count + 1u) * *index_width;
  if ((uint64_t)graph->nIndices > SIZE_MAX / *index_width)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  *indices_bytes = (size_t)graph->nIndices * *index_width;
  *map_bytes = graph->mapCscToCoo ? *indices_bytes : 0u;
  *rev_offsets_bytes = 0;
  *rev_map_bytes = 0;
  if (*deterministic) {
    if (!gatb_checked_count(graph->nSrcNodes, 1, &element_count,
                            &ignored_bytes) ||
        element_count == UINT64_MAX ||
        element_count + 1u > SIZE_MAX / *index_width)
      return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    *rev_offsets_bytes = (size_t)(element_count + 1u) * *index_width;
    *rev_map_bytes = *indices_bytes;
  }

  uint64_t src_elements = 0, dst_elements = 0, edge_elements = 0;
  uint64_t weight_elements = 0, score_elements = 0, dropout_elements = 0;
  uint64_t grad_out_elements = 0, score_task_count = 0, feature_task_count = 0;
  uint64_t source_task_count = 0, weight_task_count = 0;
  uint64_t workspace_feat_elements = 0, workspace_weight_elements = 0;
  *workspace_feat_bytes = 0;
  *workspace_weights_bytes = 0;
  if (!gatb_checked_count(graph->nSrcNodes, (uint64_t)dim_node,
                          &src_elements, src_bytes) ||
      !gatb_checked_count(graph->nDstNodes, (uint64_t)dim_node,
                          &dst_elements, dst_bytes) ||
      !gatb_checked_count(graph->nIndices, (uint64_t)dim_edge,
                          &edge_elements, edge_bytes) ||
      !gatb_checked_count(1, weight_count, &weight_elements, weights_bytes) ||
      !gatb_checked_count(graph->nIndices,
                          (uint64_t)2 * (uint64_t)params->numHeads,
                          &score_elements, scores_bytes) ||
      !gatb_checked_count(graph->nIndices, (uint64_t)params->numHeads,
                          &dropout_elements, dropout_bytes) ||
      !gatb_checked_count(graph->nDstNodes, output_width,
                          &grad_out_elements, grad_out_bytes) ||
      !gatb_checked_count(graph->nSrcNodes, (uint64_t)dim_node,
                          &element_count, grad_src_bytes) ||
      !gatb_checked_count(graph->nDstNodes, (uint64_t)dim_node,
                          &element_count, grad_dst_bytes) ||
      !gatb_checked_count(graph->nIndices, (uint64_t)dim_edge,
                          &element_count, grad_edge_bytes) ||
      !gatb_checked_count(1, weight_count, &element_count,
                          grad_weights_bytes) ||
      !gatb_checked_count(graph->nIndices,
                          (uint64_t)2 * (uint64_t)params->numHeads,
                          &element_count, grad_scores_bytes) ||
      (*deterministic &&
       (!gatb_checked_count(graph->nIndices, (uint64_t)dim_node,
                            &workspace_feat_elements, workspace_feat_bytes) ||
        !gatb_checked_count(graph->nDstNodes, weight_count,
                            &workspace_weight_elements,
                            workspace_weights_bytes))) ||
      !gatb_checked_count(graph->nDstNodes, (uint64_t)params->numHeads,
                          &score_task_count, &ignored_bytes) ||
      !gatb_checked_count(graph->nDstNodes, (uint64_t)dim_node,
                          &feature_task_count, &ignored_bytes) ||
      !gatb_checked_count(graph->nSrcNodes, (uint64_t)dim_node,
                          &source_task_count, &ignored_bytes))
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  (void)src_elements;
  (void)dst_elements;
  (void)edge_elements;
  (void)weight_elements;
  (void)score_elements;
  (void)dropout_elements;
  (void)grad_out_elements;
  (void)workspace_feat_elements;
  (void)workspace_weight_elements;
  weight_task_count = weight_count;
  *score_tasks = score_task_count;
  *feature_tasks = feature_task_count;
  *source_reduce_tasks = source_task_count;
  *weight_reduce_tasks = weight_task_count;

  *kernel_params = (nvk_cudnn_gnn_mha_gat_backward_params){
      .csc_offsets = (uint64_t)(uintptr_t)graph->cscOffsets,
      .csc_indices = (uint64_t)(uintptr_t)graph->cscIndices,
      .map_csc_to_coo = (uint64_t)(uintptr_t)graph->mapCscToCoo,
      .csc_rev_offsets = (uint64_t)(uintptr_t)graph->cscRevOffsets,
      .map_rev_to_coo = (uint64_t)(uintptr_t)graph->mapRevToCoo,
      .grad_out = (uint64_t)(uintptr_t)grad_out,
      .src_features = (uint64_t)(uintptr_t)src_features,
      .dst_features = (uint64_t)(uintptr_t)dst_features,
      .edge_features = (uint64_t)(uintptr_t)edge_features,
      .attn_weights = (uint64_t)(uintptr_t)attn_weights,
      .sm_scores = (uint64_t)(uintptr_t)sm_scores,
      .dropout_mask = (uint64_t)(uintptr_t)dropout_mask,
      .grad_attention = (uint64_t)(uintptr_t)grad_attention,
      .grad_src_features = (uint64_t)(uintptr_t)grad_src_features,
      .grad_dst_features = (uint64_t)(uintptr_t)grad_dst_features,
      .grad_edge_features = (uint64_t)(uintptr_t)grad_edge_features,
      .grad_weights = (uint64_t)(uintptr_t)grad_weights,
      .grad_sm_scores = (uint64_t)(uintptr_t)grad_sm_scores,
      .grad_wspace_feat = (uint64_t)(uintptr_t)grad_wspace_feat,
      .grad_wspace_weights = (uint64_t)(uintptr_t)grad_wspace_weights,
      .n_src_nodes = graph->nSrcNodes,
      .n_dst_nodes = graph->nDstNodes,
      .n_indices = graph->nIndices,
      .dim_node = (uint32_t)dim_node,
      .dim_edge = (uint32_t)dim_edge,
      .num_heads = (uint32_t)params->numHeads,
      .dim_head = dim_head,
      .index_width = (uint32_t)*index_width,
      .output_width = output_width,
      .activation = (uint32_t)params->activation,
      .concat_heads = (uint32_t)params->concatHeads,
      .deterministic = *deterministic ? 1u : 0u,
      .aliased_node_gradients =
          grad_src_features == grad_dst_features ? 1u : 0u,
      .activation_alpha = params->activationAlpha};
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t gatb_launch(CUfunction function, cudaStream_t stream,
                                 const nvk_cudnn_gnn_mha_gat_backward_params *p,
                                 uint64_t work_items, CUdevice device) {
  if (!work_items)
    return CUDNN_STATUS_SUCCESS;
  if (!function || !p)
    return CUDNN_STATUS_INTERNAL_ERROR;
  int max_grid_x = 0;
  int max_threads = 0;
  CUresult result = cuDeviceGetAttribute(
      &max_grid_x, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, device);
  if (result == CUDA_SUCCESS)
    result = cuDeviceGetAttribute(&max_threads,
                                  CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                                  device);
  if (result != CUDA_SUCCESS)
    return gatb_map_driver_error(result);
  if (max_grid_x <= 0 ||
      max_threads < (int)NVK_CUDNN_GNN_MHA_GAT_BWD_BLOCK_SIZE)
    return CUDNN_STATUS_NOT_SUPPORTED;
  uint64_t blocks =
      (work_items + NVK_CUDNN_GNN_MHA_GAT_BWD_BLOCK_SIZE - 1u) /
      NVK_CUDNN_GNN_MHA_GAT_BWD_BLOCK_SIZE;
  if (blocks > (uint64_t)max_grid_x)
    blocks = (uint64_t)max_grid_x;
  void *kernel_params[] = {(void *)p};
  result = cuLaunchKernel(function, (unsigned int)blocks, 1, 1,
                          NVK_CUDNN_GNN_MHA_GAT_BWD_BLOCK_SIZE, 1, 1, 0,
                          (CUstream)stream, kernel_params, NULL);
  return gatb_map_driver_error(result);
}

static cudnnStatus_t gatb_backward_impl(
    cudaStream_t stream, const cudnnGnnCscGraph_t *graph,
    const void *grad_out, const void *src_features,
    const void *dst_features, const void *edge_features,
    const void *attn_weights, const void *sm_scores,
    const float *dropout_mask, const float *grad_attention,
    void *grad_src_features, void *grad_dst_features,
    void *grad_edge_features, void *grad_weights, void *grad_sm_scores,
    void *grad_wspace_feat, void *grad_wspace_weights, int dim_node,
    int dim_edge, const cudnnGnnMhaParams_t *params,
    cudnnDataType_t data_type, cudnnDataType_t grad_data_type,
    cudnnDataType_t grad_weight_type) {
  size_t index_width = 0;
  bool deterministic = false;
  size_t offsets_bytes = 0, indices_bytes = 0, map_bytes = 0;
  size_t rev_offsets_bytes = 0, rev_map_bytes = 0, grad_out_bytes = 0;
  size_t src_bytes = 0, dst_bytes = 0, edge_bytes = 0, weights_bytes = 0;
  size_t scores_bytes = 0, dropout_bytes = 0, grad_src_bytes = 0;
  size_t grad_dst_bytes = 0, grad_edge_bytes = 0, grad_weights_bytes = 0;
  size_t grad_scores_bytes = 0, workspace_feat_bytes = 0;
  size_t workspace_weights_bytes = 0;
  uint64_t score_tasks = 0, feature_tasks = 0, source_reduce_tasks = 0;
  uint64_t weight_reduce_tasks = 0;
  nvk_cudnn_gnn_mha_gat_backward_params kernel_params = {0};
  cudnnStatus_t status = gatb_validate(
      graph, grad_out, src_features, dst_features, edge_features,
      attn_weights, sm_scores, dropout_mask, grad_attention,
      grad_src_features, grad_dst_features, grad_edge_features, grad_weights,
      grad_sm_scores, grad_wspace_feat, grad_wspace_weights, dim_node,
      dim_edge, params, data_type, grad_data_type, grad_weight_type,
      &index_width, &deterministic, &kernel_params, &score_tasks,
      &feature_tasks, &source_reduce_tasks, &weight_reduce_tasks,
      &offsets_bytes, &indices_bytes, &map_bytes, &rev_offsets_bytes,
      &rev_map_bytes, &grad_out_bytes, &src_bytes, &dst_bytes, &edge_bytes,
      &weights_bytes, &scores_bytes, &dropout_bytes, &grad_src_bytes,
      &grad_dst_bytes, &grad_edge_bytes, &grad_weights_bytes,
      &grad_scores_bytes, &workspace_feat_bytes, &workspace_weights_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if ((grad_out_bytes && !grad_out) || (src_bytes && !src_features) ||
      (dst_bytes && !dst_features) || (edge_bytes && !edge_features) ||
      (weights_bytes && !attn_weights) || (scores_bytes && !sm_scores) ||
      (grad_src_bytes && !grad_src_features) ||
      (grad_dst_bytes && !grad_dst_features) ||
      (grad_edge_bytes && !grad_edge_features) ||
      (grad_weights_bytes && !grad_weights) ||
      (grad_scores_bytes && !grad_sm_scores) ||
      (workspace_feat_bytes && !grad_wspace_feat) ||
      (workspace_weights_bytes && !grad_wspace_weights))
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  if (grad_src_features == grad_dst_features &&
      (grad_src_bytes != grad_dst_bytes || graph->nSrcNodes != graph->nDstNodes))
    return CUDNN_STATUS_BAD_PARAM;

  CUcontext context = NULL;
  CUdevice device = 0;
  status = gatb_validate_context(stream, &context, &device);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;

#define GATB_VALIDATE(pointer, bytes, align)                                  \
  do {                                                                         \
    status = gatb_validate_device_region((pointer), (bytes), (align), context);\
    if (status != CUDNN_STATUS_SUCCESS)                                        \
      return status;                                                           \
  } while (0)
  GATB_VALIDATE(graph->cscOffsets, offsets_bytes, index_width);
  if (indices_bytes)
    GATB_VALIDATE(graph->cscIndices, indices_bytes, index_width);
  if (map_bytes)
    GATB_VALIDATE(graph->mapCscToCoo, map_bytes, index_width);
  if (deterministic) {
    GATB_VALIDATE(graph->cscRevOffsets, rev_offsets_bytes, index_width);
    if (rev_map_bytes)
      GATB_VALIDATE(graph->mapRevToCoo, rev_map_bytes, index_width);
  }
  if (grad_out_bytes)
    GATB_VALIDATE(grad_out, grad_out_bytes, sizeof(float));
  if (src_bytes)
    GATB_VALIDATE(src_features, src_bytes, sizeof(float));
  if (dst_bytes)
    GATB_VALIDATE(dst_features, dst_bytes, sizeof(float));
  if (edge_bytes)
    GATB_VALIDATE(edge_features, edge_bytes, sizeof(float));
  GATB_VALIDATE(attn_weights, weights_bytes, sizeof(float));
  if (scores_bytes)
    GATB_VALIDATE(sm_scores, scores_bytes, sizeof(float));
  if (dropout_mask && dropout_bytes)
    GATB_VALIDATE(dropout_mask, dropout_bytes, sizeof(float));
  if (grad_attention && dropout_bytes)
    GATB_VALIDATE(grad_attention, dropout_bytes, sizeof(float));
  if (grad_src_bytes)
    GATB_VALIDATE(grad_src_features, grad_src_bytes, sizeof(float));
  if (grad_dst_bytes && grad_dst_features != grad_src_features)
    GATB_VALIDATE(grad_dst_features, grad_dst_bytes, sizeof(float));
  if (grad_edge_bytes)
    GATB_VALIDATE(grad_edge_features, grad_edge_bytes, sizeof(float));
  if (grad_weights_bytes)
    GATB_VALIDATE(grad_weights, grad_weights_bytes, sizeof(float));
  if (grad_scores_bytes)
    GATB_VALIDATE(grad_sm_scores, grad_scores_bytes, sizeof(float));
  if (workspace_feat_bytes)
    GATB_VALIDATE(grad_wspace_feat, workspace_feat_bytes, sizeof(float));
  if (workspace_weights_bytes)
    GATB_VALIDATE(grad_wspace_weights, workspace_weights_bytes, sizeof(float));
#undef GATB_VALIDATE

  const nvk_gatb_region reads[] = {
      {graph->cscOffsets, offsets_bytes},
      {graph->cscIndices, indices_bytes},
      {graph->mapCscToCoo, map_bytes},
      {graph->cscRevOffsets, deterministic ? rev_offsets_bytes : 0u},
      {graph->mapRevToCoo, deterministic ? rev_map_bytes : 0u},
      {grad_out, grad_out_bytes},
      {src_features, src_bytes},
      {dst_features, dst_bytes},
      {edge_features, edge_bytes},
      {attn_weights, weights_bytes},
      {sm_scores, scores_bytes},
      {dropout_mask, dropout_mask ? dropout_bytes : 0u},
      {grad_attention, grad_attention ? dropout_bytes : 0u}};
  const nvk_gatb_region writes[] = {
      {grad_src_features, grad_src_bytes},
      {grad_dst_features, grad_dst_features == grad_src_features
                              ? 0u
                              : grad_dst_bytes},
      {grad_edge_features, grad_edge_bytes},
      {grad_weights, grad_weights_bytes},
      {grad_sm_scores, grad_scores_bytes},
      {grad_wspace_feat, deterministic ? workspace_feat_bytes : 0u},
      {grad_wspace_weights, deterministic ? workspace_weights_bytes : 0u}};
  for (size_t write = 0; write < sizeof(writes) / sizeof(writes[0]); ++write) {
    for (size_t read = 0; read < sizeof(reads) / sizeof(reads[0]); ++read)
      if (gatb_regions_overlap(writes[write], reads[read]))
        return CUDNN_STATUS_BAD_PARAM;
    for (size_t other = write + 1u;
         other < sizeof(writes) / sizeof(writes[0]); ++other)
      if (gatb_regions_overlap(writes[write], writes[other]))
        return CUDNN_STATUS_BAD_PARAM;
  }

  CUfunction zero = NULL, scores = NULL, features = NULL;
  CUfunction reduce_source = NULL, reduce_weights = NULL;
  status = gatb_get_functions(context, &zero, &scores, &features,
                              &reduce_source, &reduce_weights);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;

  if (grad_src_bytes) {
    kernel_params.init_output = (uint64_t)(uintptr_t)grad_src_features;
    kernel_params.init_count = grad_src_bytes / sizeof(float);
    status = gatb_launch(zero, stream, &kernel_params,
                         kernel_params.init_count, device);
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
  }
  if (!deterministic && grad_weights_bytes) {
    kernel_params.init_output = (uint64_t)(uintptr_t)grad_weights;
    kernel_params.init_count = grad_weights_bytes / sizeof(float);
    status = gatb_launch(zero, stream, &kernel_params,
                         kernel_params.init_count, device);
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
  }
  status = gatb_launch(scores, stream, &kernel_params, score_tasks, device);
  if (status == CUDNN_STATUS_SUCCESS)
    status = gatb_launch(features, stream, &kernel_params, feature_tasks,
                         device);
  if (status == CUDNN_STATUS_SUCCESS && deterministic)
    status = gatb_launch(reduce_source, stream, &kernel_params,
                         source_reduce_tasks, device);
  if (status == CUDNN_STATUS_SUCCESS && deterministic)
    status = gatb_launch(reduce_weights, stream, &kernel_params,
                         weight_reduce_tasks, device);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGnnMhaGatBackward(
    cudaStream_t stream, const cudnnGnnCscGraph_t *graph,
    const void *gradOut, const void *srcFeatures, const void *dstFeatures,
    const void *edgeFeatures, const void *attnWeights, const void *smScores,
    const float *dropoutMask, const float *gradAttention,
    void *gradSrcFeatures, void *gradDstFeatures, void *gradEdgeFeatures,
    void *gradWeights, void *gradSmScores, void *gradWspaceFeat,
    void *gradWspaceWeights, int dimNode, int dimEdge,
    const cudnnGnnMhaParams_t *params, cudnnDataType_t dataType,
    cudnnDataType_t gradDataType, cudnnDataType_t gradWeightType) {
  NVK_CUDNN_API_GUARD();
  const cudnnStatus_t status = gatb_backward_impl(
      stream, graph, gradOut, srcFeatures, dstFeatures, edgeFeatures,
      attnWeights, smScores, dropoutMask, gradAttention, gradSrcFeatures,
      gradDstFeatures, gradEdgeFeatures, gradWeights, gradSmScores,
      gradWspaceFeat, gradWspaceWeights, dimNode, dimEdge, params, dataType,
      gradDataType, gradWeightType);
  nvk_cudnn_error_record(status, "cudnnGnnMhaGatBackward", NULL);
  return status;
}
