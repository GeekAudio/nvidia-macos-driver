#define _DARWIN_C_SOURCE 1
#include "cuda_subset.h"
#include "cudnn_api_lock.h"
#include "include/cudnn_gnn_mha_gat_v2.h"
#include "cudnn_error_internal.h"
#include "kernels/cudnn/gnn_mha_gat_v2_f32_abi.h"

#include <dlfcn.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define GATV2_MAX_ELEMENTS UINT64_C(0x80000000)
#define GATV2_KERNEL_ENV "NVK_CUDNN_GNN_MHA_GAT_V2_CUBIN"

typedef struct nvk_gnn_mha_gat_v2_module {
  CUcontext context;
  CUmodule module;
  CUfunction scores;
  CUfunction output;
  struct nvk_gnn_mha_gat_v2_module *next;
} nvk_gnn_mha_gat_module;

typedef struct {
  const void *pointer;
  size_t bytes;
} nvk_gnn_mha_gat_v2_region;

static pthread_mutex_t g_gatv2_lock = PTHREAD_MUTEX_INITIALIZER;
static nvk_gnn_mha_gat_module *g_gatv2_modules;

static cudnnStatus_t gatv2_map_driver_error(CUresult result) {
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

static bool gatv2_find_kernel_path(char *path, size_t capacity) {
  const char *override = getenv(GATV2_KERNEL_ENV);
  if (override && *override) {
    if (strlen(override) >= capacity || access(override, R_OK) != 0)
      return false;
    const int length = snprintf(path, capacity, "%s", override);
    return length > 0 && (size_t)length < capacity;
  }

  static const char *const candidates[] = {
      "../kernels/cudnn/gnn_mha_gat_v2_f32.sm_86.cubin",
      "../cuda/kernels/cudnn/gnn_mha_gat_v2_f32.sm_86.cubin",
      "kernels/cudnn/gnn_mha_gat_v2_f32.sm_86.cubin",
      "../share/nvk-cuda/kernels/cudnn/gnn_mha_gat_v2_f32.sm_86.cubin"};
  Dl_info info;
  char library_path[PATH_MAX];
  if (dladdr((const void *)(uintptr_t)&cudnnGnnMhaGatV2Forward, &info) == 0 ||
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

static cudnnStatus_t gatv2_get_functions(CUcontext context, CUfunction *scores,
                                       CUfunction *output) {
  if (!context || !scores || !output)
    return CUDNN_STATUS_BAD_PARAM;
  pthread_mutex_lock(&g_gatv2_lock);
  for (nvk_gnn_mha_gat_module *item = g_gatv2_modules; item;
       item = item->next) {
    if (item->context == context) {
      *scores = item->scores;
      *output = item->output;
      pthread_mutex_unlock(&g_gatv2_lock);
      return CUDNN_STATUS_SUCCESS;
    }
  }

  char path[PATH_MAX];
  if (!gatv2_find_kernel_path(path, sizeof(path))) {
    pthread_mutex_unlock(&g_gatv2_lock);
    return CUDNN_STATUS_NOT_SUPPORTED_RUNTIME_PREREQUISITE_MISSING;
  }
  nvk_gnn_mha_gat_module *item = calloc(1, sizeof(*item));
  if (!item) {
    pthread_mutex_unlock(&g_gatv2_lock);
    return CUDNN_STATUS_ALLOC_FAILED;
  }
  CUresult result = cuModuleLoad(&item->module, path);
  if (result == CUDA_SUCCESS)
    result = cuModuleGetFunction(&item->scores, item->module,
                                 "nvk_cudnn_gnn_mha_gat_v2_scores_f32_v1");
  if (result == CUDA_SUCCESS)
    result = cuModuleGetFunction(&item->output, item->module,
                                 "nvk_cudnn_gnn_mha_gat_v2_output_f32_v1");
  if (result != CUDA_SUCCESS) {
    if (item->module)
      (void)cuModuleUnload(item->module);
    free(item);
    pthread_mutex_unlock(&g_gatv2_lock);
    return gatv2_map_driver_error(result);
  }
  item->context = context;
  item->next = g_gatv2_modules;
  g_gatv2_modules = item;
  *scores = item->scores;
  *output = item->output;
  pthread_mutex_unlock(&g_gatv2_lock);
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t gatv2_validate_context(cudaStream_t stream,
                                         CUcontext *context,
                                         CUdevice *device) {
  CUresult result = cuInit(0);
  if (result != CUDA_SUCCESS)
    return gatv2_map_driver_error(result);
  CUcontext current = NULL;
  result = cuCtxGetCurrent(&current);
  if (result != CUDA_SUCCESS)
    return gatv2_map_driver_error(result);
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
    return gatv2_map_driver_error(result);
  /* The checked artifact targets sm_86; this subset is currently validated
   * only for compute capability 8.6 and later devices in the same major. */
  if (major != 8 || minor < 6)
    return CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH;
  *context = current;
  return CUDNN_STATUS_SUCCESS;
}

static size_t gatv2_index_width(cudnnDataType_t type) {
  if (type == CUDNN_DATA_INT32)
    return sizeof(int32_t);
  if (type == CUDNN_DATA_INT64)
    return sizeof(int64_t);
  return 0;
}

static bool gatv2_checked_count(int64_t rows, uint64_t columns,
                              uint64_t *elements, size_t *bytes) {
  if (!elements || !bytes || rows < 0)
    return false;
  const uint64_t row_count = (uint64_t)rows;
  if (columns && row_count > GATV2_MAX_ELEMENTS / columns)
    return false;
  const uint64_t count = row_count * columns;
  if (count > GATV2_MAX_ELEMENTS || count > SIZE_MAX / sizeof(float))
    return false;
  *elements = count;
  *bytes = (size_t)count * sizeof(float);
  return true;
}

static bool gatv2_regions_overlap(nvk_gnn_mha_gat_v2_region left,
                                  nvk_gnn_mha_gat_v2_region right) {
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

static cudnnStatus_t gatv2_validate_device_region(const void *pointer,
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

static cudnnStatus_t gatv2_validate(
    const cudnnGnnCscGraph_t *graph, const void *src_features,
    const void *dst_features, const void *edge_features,
    const void *attn_weights, const float *dropout_mask, void *output,
    void *sm_scores, void *act_scores, int dim_node,
    const cudnnGnnMhaParams_t *params, cudnnDataType_t data_type,
    size_t *index_width, nvk_cudnn_gnn_mha_gat_v2_params *kernel_params,
    uint64_t *score_tasks, uint64_t *output_tasks, size_t *offsets_bytes,
    size_t *indices_bytes, size_t *map_bytes, size_t *src_bytes,
    size_t *dst_bytes, size_t *edge_bytes, size_t *weights_bytes,
    size_t *dropout_bytes, size_t *output_bytes, size_t *scores_bytes,
    size_t *act_scores_bytes) {
  if (!graph || !params || !index_width || !kernel_params || !score_tasks ||
      !output_tasks || !offsets_bytes || !indices_bytes || !map_bytes ||
      !src_bytes || !dst_bytes || !edge_bytes || !weights_bytes ||
      !dropout_bytes || !output_bytes || !scores_bytes || !act_scores_bytes)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  if (data_type != CUDNN_DATA_FLOAT)
    return CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
  if (graph->nSrcNodes < 0 || graph->nDstNodes < 0 ||
      graph->nIndices < 0 || graph->nDstNodes == INT64_MAX ||
      (graph->nDstNodes == 0 && graph->nIndices != 0))
    return CUDNN_STATUS_BAD_PARAM;
  *index_width = gatv2_index_width(graph->idxType);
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

  if (dim_node <= 0 || params->numHeads <= 0 ||
      dim_node % params->numHeads != 0 ||
      (params->concatHeads != 0 && params->concatHeads != 1) ||
      params->activation < CUDNN_GNN_ACT_LINEAR ||
      params->activation > CUDNN_GNN_ACT_LEAKY_RELU ||
      (params->activation == CUDNN_GNN_ACT_LEAKY_RELU &&
       !(params->activationAlpha > 0.0f)) ||
      !attn_weights)
    return CUDNN_STATUS_BAD_PARAM;

  const uint32_t dim_head = (uint32_t)(dim_node / params->numHeads);
  const uint32_t output_width = params->concatHeads ? (uint32_t)dim_node
                                                    : dim_head;
  uint64_t offset_count = 0;
  size_t unused_count_bytes = 0;
  if (!gatv2_checked_count(graph->nDstNodes, 1, &offset_count,
                           &unused_count_bytes) ||
      offset_count == UINT64_MAX ||
      offset_count + 1u > SIZE_MAX / *index_width)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  *offsets_bytes = (size_t)(offset_count + 1u) * *index_width;
  if ((uint64_t)graph->nIndices > SIZE_MAX / *index_width)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  *indices_bytes = (size_t)graph->nIndices * *index_width;
  *map_bytes = graph->mapCscToCoo ? *indices_bytes : 0u;

  uint64_t src_elements = 0, dst_elements = 0, edge_elements = 0;
  uint64_t weight_elements = 0, dropout_elements = 0, score_elements = 0;
  uint64_t act_elements = 0, output_elements = 0, score_task_count = 0;
  size_t task_bytes = 0;
  if (!gatv2_checked_count(graph->nSrcNodes, (uint64_t)dim_node,
                           &src_elements, src_bytes) ||
      !gatv2_checked_count(graph->nDstNodes, (uint64_t)dim_node,
                           &dst_elements, dst_bytes) ||
      !gatv2_checked_count(edge_features ? graph->nIndices : 0,
                           (uint64_t)dim_node, &edge_elements, edge_bytes) ||
      !gatv2_checked_count(1, (uint64_t)dim_node, &weight_elements,
                           weights_bytes) ||
      !gatv2_checked_count(graph->nIndices, (uint64_t)params->numHeads,
                           &dropout_elements, dropout_bytes) ||
      !gatv2_checked_count(graph->nIndices,
                           (uint64_t)2 * (uint64_t)params->numHeads,
                           &score_elements, scores_bytes) ||
      !gatv2_checked_count(graph->nIndices, (uint64_t)dim_node, &act_elements,
                           act_scores_bytes) ||
      !gatv2_checked_count(graph->nDstNodes, output_width, &output_elements,
                           output_bytes) ||
      !gatv2_checked_count(graph->nDstNodes, (uint64_t)params->numHeads,
                           &score_task_count, &task_bytes))
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  (void)src_elements;
  (void)dst_elements;
  (void)edge_elements;
  (void)weight_elements;
  (void)dropout_elements;
  (void)score_elements;
  (void)act_elements;
  *score_tasks = score_task_count;
  *output_tasks = output_elements;
  *kernel_params = (nvk_cudnn_gnn_mha_gat_v2_params){
      .csc_offsets = (uint64_t)(uintptr_t)graph->cscOffsets,
      .csc_indices = (uint64_t)(uintptr_t)graph->cscIndices,
      .map_csc_to_coo = (uint64_t)(uintptr_t)graph->mapCscToCoo,
      .src_features = (uint64_t)(uintptr_t)src_features,
      .dst_features = (uint64_t)(uintptr_t)dst_features,
      .edge_features = (uint64_t)(uintptr_t)edge_features,
      .attn_weights = (uint64_t)(uintptr_t)attn_weights,
      .dropout_mask = (uint64_t)(uintptr_t)dropout_mask,
      .output = (uint64_t)(uintptr_t)output,
      .sm_scores = (uint64_t)(uintptr_t)sm_scores,
      .act_scores = (uint64_t)(uintptr_t)act_scores,
      .n_src_nodes = graph->nSrcNodes,
      .n_dst_nodes = graph->nDstNodes,
      .n_indices = graph->nIndices,
      .dim_node = (uint32_t)dim_node,
      .num_heads = (uint32_t)params->numHeads,
      .dim_head = dim_head,
      .index_width = (uint32_t)*index_width,
      .activation = (uint32_t)params->activation,
      .concat_heads = (uint32_t)params->concatHeads,
      .activation_alpha = params->activationAlpha};
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t gatv2_launch(CUfunction function, cudaStream_t stream,
                                const nvk_cudnn_gnn_mha_gat_v2_params *params,
                                uint64_t work_items, CUdevice device) {
  if (!work_items)
    return CUDNN_STATUS_SUCCESS;
  if (!function || !params)
    return CUDNN_STATUS_INTERNAL_ERROR;
  int max_grid_x = 0;
  int max_threads_per_block = 0;
  CUresult result = cuDeviceGetAttribute(
      &max_grid_x, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, device);
  if (result == CUDA_SUCCESS)
    result = cuDeviceGetAttribute(&max_threads_per_block,
                                  CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                                  device);
  if (result != CUDA_SUCCESS)
    return gatv2_map_driver_error(result);
  if (max_grid_x <= 0 ||
      max_threads_per_block < (int)NVK_CUDNN_GNN_MHA_GAT_V2_BLOCK_SIZE)
    return CUDNN_STATUS_NOT_SUPPORTED;

  uint64_t blocks =
      (work_items + NVK_CUDNN_GNN_MHA_GAT_V2_BLOCK_SIZE - 1u) /
      NVK_CUDNN_GNN_MHA_GAT_V2_BLOCK_SIZE;
  if (blocks > (uint64_t)max_grid_x)
    blocks = (uint64_t)max_grid_x;
  void *kernel_params[] = {(void *)params};
  result = cuLaunchKernel(function, (unsigned int)blocks, 1, 1,
                          NVK_CUDNN_GNN_MHA_GAT_V2_BLOCK_SIZE, 1, 1, 0,
                          (CUstream)stream, kernel_params, NULL);
  return gatv2_map_driver_error(result);
}

static cudnnStatus_t gatv2_forward_impl(
    cudaStream_t stream, const cudnnGnnCscGraph_t *graph,
    const void *src_features, const void *dst_features,
    const void *edge_features, const void *attn_weights,
    const float *dropout_mask, void *output, void *sm_scores,
    void *act_scores, int dim_node, const cudnnGnnMhaParams_t *params,
    cudnnDataType_t data_type) {
  size_t index_width = 0, offsets_bytes = 0, indices_bytes = 0, map_bytes = 0;
  size_t src_bytes = 0, dst_bytes = 0, edge_bytes = 0, weights_bytes = 0;
  size_t dropout_bytes = 0, output_bytes = 0, scores_bytes = 0;
  size_t act_scores_bytes = 0;
  uint64_t score_tasks = 0, output_tasks = 0;
  nvk_cudnn_gnn_mha_gat_v2_params kernel_params = {0};
  cudnnStatus_t status = gatv2_validate(
      graph, src_features, dst_features, edge_features, attn_weights,
      dropout_mask, output, sm_scores, act_scores, dim_node, params,
      data_type, &index_width, &kernel_params, &score_tasks, &output_tasks,
      &offsets_bytes, &indices_bytes, &map_bytes, &src_bytes, &dst_bytes,
      &edge_bytes, &weights_bytes, &dropout_bytes, &output_bytes,
      &scores_bytes, &act_scores_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if ((output_bytes != 0 && !output) || (scores_bytes != 0 && !sm_scores) ||
      (act_scores_bytes != 0 && !act_scores) ||
      (src_bytes != 0 && !src_features) ||
      (dst_bytes != 0 && !dst_features) ||
      (edge_bytes != 0 && !edge_features) ||
      (weights_bytes != 0 && !attn_weights))
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;

  CUcontext context = NULL;
  CUdevice device = 0;
  status = gatv2_validate_context(stream, &context, &device);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = gatv2_validate_device_region(graph->cscOffsets, offsets_bytes,
                                      index_width, context);
  if (status == CUDNN_STATUS_SUCCESS && indices_bytes)
    status = gatv2_validate_device_region(graph->cscIndices, indices_bytes,
                                        index_width, context);
  if (status == CUDNN_STATUS_SUCCESS && map_bytes)
    status = gatv2_validate_device_region(graph->mapCscToCoo, map_bytes,
                                        index_width, context);
  if (status == CUDNN_STATUS_SUCCESS && src_bytes)
    status = gatv2_validate_device_region(src_features, src_bytes, sizeof(float),
                                        context);
  if (status == CUDNN_STATUS_SUCCESS && dst_bytes)
    status = gatv2_validate_device_region(dst_features, dst_bytes, sizeof(float),
                                        context);
  if (status == CUDNN_STATUS_SUCCESS && edge_bytes)
    status = gatv2_validate_device_region(edge_features, edge_bytes,
                                        sizeof(float), context);
  if (status == CUDNN_STATUS_SUCCESS && weights_bytes)
    status = gatv2_validate_device_region(attn_weights, weights_bytes,
                                        sizeof(float), context);
  if (status == CUDNN_STATUS_SUCCESS && dropout_bytes && dropout_mask)
    status = gatv2_validate_device_region(dropout_mask, dropout_bytes,
                                        sizeof(float), context);
  if (status == CUDNN_STATUS_SUCCESS && output_bytes)
    status = gatv2_validate_device_region(output, output_bytes, sizeof(float),
                                        context);
  if (status == CUDNN_STATUS_SUCCESS && scores_bytes)
    status = gatv2_validate_device_region(sm_scores, scores_bytes,
                                        sizeof(float), context);
  if (status == CUDNN_STATUS_SUCCESS && act_scores_bytes)
    status = gatv2_validate_device_region(act_scores, act_scores_bytes,
                                          sizeof(float), context);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;

  const nvk_gnn_mha_gat_v2_region reads[] = {
      {graph->cscOffsets, offsets_bytes},
      {graph->cscIndices, indices_bytes},
      {graph->mapCscToCoo, map_bytes},
      {src_features, src_bytes},
      {dst_features, dst_bytes},
      {edge_features, edge_bytes},
      {attn_weights, weights_bytes},
      {dropout_mask, dropout_mask ? dropout_bytes : 0u}};
  const nvk_gnn_mha_gat_v2_region writes[] = {
      {output, output_bytes},
      {sm_scores, scores_bytes},
      {act_scores, act_scores_bytes}};
  for (size_t write_index = 0;
       write_index < sizeof(writes) / sizeof(writes[0]); ++write_index) {
    for (size_t read_index = 0;
         read_index < sizeof(reads) / sizeof(reads[0]); ++read_index)
      if (gatv2_regions_overlap(writes[write_index], reads[read_index]))
        return CUDNN_STATUS_BAD_PARAM;
    for (size_t other = write_index + 1u;
         other < sizeof(writes) / sizeof(writes[0]); ++other)
      if (gatv2_regions_overlap(writes[write_index], writes[other]))
        return CUDNN_STATUS_BAD_PARAM;
  }
  if (graph->nDstNodes == 0)
    return CUDNN_STATUS_SUCCESS;

  CUfunction scores = NULL, output_function = NULL;
  status = gatv2_get_functions(context, &scores, &output_function);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = gatv2_launch(scores, stream, &kernel_params, score_tasks, device);
  if (status == CUDNN_STATUS_SUCCESS)
    status = gatv2_launch(output_function, stream, &kernel_params, output_tasks,
                        device);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGnnMhaGatV2Forward(
    cudaStream_t stream, const cudnnGnnCscGraph_t *graph,
    const void *srcFeatures, const void *dstFeatures,
    const void *edgeFeatures, const void *attnWeights,
    const float *dropoutMask, void *output, void *smScores, void *actScores,
    int dimNode, const cudnnGnnMhaParams_t *params,
    cudnnDataType_t dataType) {
  NVK_CUDNN_API_GUARD();
  const cudnnStatus_t status = gatv2_forward_impl(
      stream, graph, srcFeatures, dstFeatures, edgeFeatures, attnWeights,
      dropoutMask, output, smScores, actScores, dimNode, params, dataType);
  nvk_cudnn_error_record(status, "cudnnGnnMhaGatV2Forward", NULL);
  return status;
}
