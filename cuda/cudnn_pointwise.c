#define _DARWIN_C_SOURCE 1
#include "cudnn_pointwise_internal.h"

#include <dlfcn.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define POINTWISE_KERNEL_ENV "NVK_CUDNN_POINTWISE_CUBIN"
#define POINTWISE_KERNEL_NAME "nvk_cudnn_pointwise_f32"
#define POINTWISE_BLOCK_SIZE 128u

struct PointwiseModuleCache {
  CUcontext context;
  unsigned long long context_id;
  CUmodule module;
  CUfunction function;
  CUfunction strided_function;
  CUfunction host_value_function;
  uint32_t max_grid_x;
  struct PointwiseModuleCache *next;
};

static struct PointwiseModuleCache *g_module_cache;

static cudnnStatus_t map_driver_error(CUresult result)
{
  switch (result) {
  case CUDA_SUCCESS:
    return CUDNN_STATUS_SUCCESS;
  case CUDA_ERROR_OUT_OF_MEMORY:
    return CUDNN_STATUS_INTERNAL_ERROR_DEVICE_ALLOCATION_FAILED;
  case CUDA_ERROR_NOT_INITIALIZED:
  case CUDA_ERROR_DEINITIALIZED:
  case CUDA_ERROR_INVALID_CONTEXT:
    return CUDNN_STATUS_NOT_INITIALIZED;
  case CUDA_ERROR_NOT_SUPPORTED:
    return CUDNN_STATUS_NOT_SUPPORTED;
  case CUDA_ERROR_INVALID_IMAGE:
  case CUDA_ERROR_INVALID_PTX:
    return CUDNN_STATUS_ARCH_MISMATCH;
  case CUDA_ERROR_FILE_NOT_FOUND:
  case CUDA_ERROR_INVALID_VALUE:
  case CUDA_ERROR_INVALID_HANDLE:
  case CUDA_ERROR_NOT_FOUND:
    return CUDNN_STATUS_BAD_PARAM;
  default:
    return CUDNN_STATUS_EXECUTION_FAILED_CUDA_DRIVER;
  }
}

static bool pointwise_kind_uses_b(uint32_t kind)
{
  return kind == NVK_CUDNN_POINTWISE_ADD ||
         kind == NVK_CUDNN_POINTWISE_MUL ||
         kind == NVK_CUDNN_POINTWISE_SUB ||
         kind == NVK_CUDNN_POINTWISE_DIV ||
         kind == NVK_CUDNN_POINTWISE_MIN ||
         kind == NVK_CUDNN_POINTWISE_MAX;
}

static bool find_kernel_path(char *path, size_t capacity)
{
  const char *override = getenv(POINTWISE_KERNEL_ENV);
  if (override && *override) {
    int length = snprintf(path, capacity, "%s", override);
    return length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0;
  }

  Dl_info info;
  char library_path[PATH_MAX];
  if (dladdr((const void *)(uintptr_t)nvk_cudnn_pointwise_execute, &info) == 0 ||
      !info.dli_fname || strlen(info.dli_fname) >= sizeof(library_path))
    return false;
  memcpy(library_path, info.dli_fname, strlen(info.dli_fname) + 1u);
  char *slash = strrchr(library_path, '/');
  if (!slash)
    return false;
  *slash = '\0';

  static const char *const candidates[] = {
      "../kernels/cudnn/pointwise_f32.sm_86.cubin",
      "../../kernels/cudnn/pointwise_f32.sm_86.cubin",
      "../cuda/kernels/cudnn/pointwise_f32.sm_86.cubin",
      "kernels/cudnn/pointwise_f32.sm_86.cubin",
      "../share/nvk-cuda/kernels/cudnn/pointwise_f32.sm_86.cubin"};
  for (size_t index = 0; index < sizeof(candidates) / sizeof(candidates[0]);
       ++index) {
    int length = snprintf(path, capacity, "%s/%s", library_path,
                          candidates[index]);
    if (length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0)
      return true;
  }
  return false;
}

static void discard_destroyed_contexts(void)
{
  struct PointwiseModuleCache **link = &g_module_cache;
  while (*link) {
    struct PointwiseModuleCache *entry = *link;
    unsigned long long live_context_id = 0;
    CUresult result = cuCtxGetId(entry->context, &live_context_id);
    if (result == CUDA_ERROR_INVALID_CONTEXT ||
        result == CUDA_ERROR_INVALID_HANDLE) {
      *link = entry->next;
      free(entry);
      continue;
    }
    if (result == CUDA_SUCCESS && live_context_id != entry->context_id) {
      *link = entry->next;
      free(entry);
      continue;
    }
    link = &entry->next;
  }
}

static cudnnStatus_t ensure_kernel(struct PointwiseModuleCache **cache_out)
{
  if (!cache_out)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  *cache_out = NULL;

  cudaError_t cuda_error = cudaGetDevice(&(int){0});
  if (cuda_error != cudaSuccess)
    return cuda_error == cudaErrorMemoryAllocation
               ? CUDNN_STATUS_INTERNAL_ERROR_DEVICE_ALLOCATION_FAILED
               : cuda_error == cudaErrorNotSupported
                     ? CUDNN_STATUS_NOT_SUPPORTED
                     : CUDNN_STATUS_NOT_INITIALIZED;

  CUcontext context = NULL;
  CUresult result = cuCtxGetCurrent(&context);
  if (result != CUDA_SUCCESS)
    return map_driver_error(result);
  if (!context)
    return CUDNN_STATUS_NOT_INITIALIZED;
  unsigned long long context_id = 0;
  result = cuCtxGetId(context, &context_id);
  if (result != CUDA_SUCCESS)
    return map_driver_error(result);

  discard_destroyed_contexts();
  for (struct PointwiseModuleCache *entry = g_module_cache; entry;
       entry = entry->next) {
    if (entry->context == context && entry->context_id == context_id) {
      *cache_out = entry;
      return CUDNN_STATUS_SUCCESS;
    }
  }

  CUdevice device = 0;
  result = cuDeviceGet(&device, 0);
  if (result != CUDA_SUCCESS)
    return map_driver_error(result);
  int max_grid_x = 0;
  result = cuDeviceGetAttribute(&max_grid_x, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X,
                                device);
  if (result != CUDA_SUCCESS)
    return map_driver_error(result);
  if (max_grid_x <= 0)
    return CUDNN_STATUS_NOT_SUPPORTED;

  char path[PATH_MAX];
  if (!find_kernel_path(path, sizeof(path)))
    return CUDNN_STATUS_NOT_SUPPORTED;
  struct PointwiseModuleCache *entry = calloc(1, sizeof(*entry));
  if (!entry)
    return CUDNN_STATUS_INTERNAL_ERROR_HOST_ALLOCATION_FAILED;
  result = cuModuleLoad(&entry->module, path);
  if (result != CUDA_SUCCESS)
    goto module_load_failed;
  result = cuModuleGetFunction(&entry->function, entry->module,
                               POINTWISE_KERNEL_NAME);
  if (result != CUDA_SUCCESS) {
    (void)cuModuleUnload(entry->module);
    goto module_load_failed;
  }
  entry->context = context;
  entry->context_id = context_id;
  entry->max_grid_x = (uint32_t)max_grid_x;
  entry->next = g_module_cache;
  g_module_cache = entry;
  *cache_out = entry;
  return CUDNN_STATUS_SUCCESS;

module_load_failed: {
  cudnnStatus_t status = map_driver_error(result);
  free(entry);
  return status;
}
}

static cudnnStatus_t validate_strided_function(CUfunction function)
{
  uint32_t count = 0;
  size_t offset = 0, size = 0;
  CUresult result = nvkCuFunctionGetParameterCount(function, &count);
  if (result == CUDA_SUCCESS && count == 1)
    result = cuFuncGetParamInfo(function, 0, &offset, &size);
  if (result != CUDA_SUCCESS)
    return map_driver_error(result);
  return count == 1 && offset == 0 &&
                 size == sizeof(nvk_cudnn_pointwise_params)
             ? CUDNN_STATUS_SUCCESS
             : CUDNN_STATUS_ARCH_MISMATCH;
}

static cudnnStatus_t select_kernel(struct PointwiseModuleCache *entry,
                                   bool strided, bool host_value,
                                   CUfunction *function)
{
  if (host_value) {
    if (!strided)
      return CUDNN_STATUS_NOT_SUPPORTED;
    if (!entry->host_value_function) {
      CUfunction candidate = NULL;
      CUresult result = cuModuleGetFunction(
          &candidate, entry->module,
          "nvk_cudnn_pointwise_strided_value_v1");
      if (result == CUDA_ERROR_NOT_FOUND)
        return CUDNN_STATUS_NOT_SUPPORTED;
      if (result != CUDA_SUCCESS)
        return map_driver_error(result);
      cudnnStatus_t status = validate_strided_function(candidate);
      if (status != CUDNN_STATUS_SUCCESS)
        return status;
      entry->host_value_function = candidate;
    }
    *function = entry->host_value_function;
    return CUDNN_STATUS_SUCCESS;
  }
  if (!strided) {
    *function = entry->function;
    return CUDNN_STATUS_SUCCESS;
  }
  if (!entry->strided_function) {
    CUfunction candidate = NULL;
    CUresult result = cuModuleGetFunction(&candidate, entry->module,
                                          "nvk_cudnn_pointwise_strided_v3");
    if (result == CUDA_ERROR_NOT_FOUND)
      return CUDNN_STATUS_NOT_SUPPORTED;
    if (result != CUDA_SUCCESS)
      return map_driver_error(result);
    cudnnStatus_t status = validate_strided_function(candidate);
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
    entry->strided_function = candidate;
  }
  *function = entry->strided_function;
  return CUDNN_STATUS_SUCCESS;
}

cudnnStatus_t nvk_cudnn_pointwise_prepare(bool strided, bool host_value)
{
  struct PointwiseModuleCache *entry = NULL;
  cudnnStatus_t status = ensure_kernel(&entry);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  CUfunction function;
  return select_kernel(entry, strided, host_value, &function);
}

cudnnStatus_t nvk_cudnn_pointwise_execute(nvk_cudnn_pointwise_params *p,
                                        bool strided, cudaStream_t stream)
{
  const bool x_host_value =
      p && p->x_type == NVK_CUDNN_POINTWISE_HOST_VALUE_F32;
  const bool b_host_value =
      p && p->b_type == NVK_CUDNN_POINTWISE_HOST_VALUE_F32;
  const bool host_value = x_host_value || b_host_value;
  if (!p || !p->z)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  if (host_value && !strided)
    return CUDNN_STATUS_NOT_SUPPORTED;
  if ((!x_host_value && !p->x) ||
      (pointwise_kind_uses_b(p->kind) && !b_host_value && !p->b) ||
      (!pointwise_kind_uses_b(p->kind) && b_host_value))
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  struct PointwiseModuleCache *entry = NULL;
  cudnnStatus_t status = ensure_kernel(&entry);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  CUfunction function;
  status = select_kernel(entry, strided, host_value, &function);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;

  const uint64_t block_count =
      ((uint64_t)p->count + POINTWISE_BLOCK_SIZE - 1u) / POINTWISE_BLOCK_SIZE;
  if (block_count == 0 || block_count > entry->max_grid_x)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;

  void *strided_parameters[] = {p};
  void *dense_parameters[] = {
      &p->x, &p->b, &p->z, &p->count,
      &p->dimensions[1], &p->dimensions[2], &p->dimensions[3], &p->dimensions[4],
      &p->x_strides[1], &p->x_strides[2], &p->x_strides[3], &p->x_strides[4],
      &p->b_strides[1], &p->b_strides[2], &p->b_strides[3], &p->b_strides[4],
      &p->kind, &p->alpha1, &p->alpha2, &p->relu_lower,
      &p->relu_upper, &p->relu_slope, &p->propagate_nan,
      &p->elu_alpha, &p->swish_beta};
  CUresult result = cuLaunchKernel(
      function, (unsigned int)block_count, 1, 1, POINTWISE_BLOCK_SIZE, 1, 1,
      0, (CUstream)stream, strided ? strided_parameters : dense_parameters, NULL);
  return map_driver_error(result);
}
