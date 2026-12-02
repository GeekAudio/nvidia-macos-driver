#define _DARWIN_C_SOURCE 1
#include "cudnn_pointwise_internal.h"

#include <dlfcn.h>
#include <limits.h>
#include <math.h>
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

cudnnStatus_t nvk_cudnn_pointwise_prepare(void)
{
  struct PointwiseModuleCache *entry = NULL;
  return ensure_kernel(&entry);
}

static bool checked_geometry(const int32_t dims[4],
                             const int32_t strides[4],
                             uint32_t *element_count)
{
  uint64_t elements = 1u;
  uint64_t max_offset = 0u;
  for (size_t axis = 0; axis < 4u; ++axis) {
    if (dims[axis] <= 0 || strides[axis] < 0)
      return false;
    elements *= (uint32_t)dims[axis];
    if (elements > UINT32_MAX)
      return false;
    max_offset += (uint64_t)(uint32_t)(dims[axis] - 1) *
                  (uint32_t)strides[axis];
    if (max_offset > UINT32_MAX)
      return false;
  }
  *element_count = (uint32_t)elements;
  return true;
}

cudnnStatus_t nvk_cudnn_pointwise_execute(
    CUdeviceptr x,
    CUdeviceptr b,
    CUdeviceptr z,
    const int32_t z_dims[4],
    const int32_t x_strides[4],
    const int32_t b_strides[4],
    nvk_cudnn_pointwise_kind kind,
    float alpha1,
    float alpha2,
    float relu_lower_clip,
    float relu_upper_clip,
    float relu_lower_slope,
    int32_t nan_propagation,
    cudaStream_t stream)
{
  if (!x || !z || !z_dims || !x_strides || !b_strides)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  if (kind != NVK_CUDNN_POINTWISE_ADD && kind != NVK_CUDNN_POINTWISE_MUL &&
      kind != NVK_CUDNN_POINTWISE_RELU_FWD)
    return CUDNN_STATUS_NOT_SUPPORTED;
  if (kind != NVK_CUDNN_POINTWISE_RELU_FWD && !b)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  if (nan_propagation != 0 && nan_propagation != 1)
    return CUDNN_STATUS_NOT_SUPPORTED;
  if (kind == NVK_CUDNN_POINTWISE_RELU_FWD &&
      (isnan(relu_lower_clip) || isnan(relu_upper_clip) ||
       relu_lower_clip > relu_upper_clip || !isfinite(relu_lower_slope)))
    return CUDNN_STATUS_BAD_PARAM;

  uint32_t element_count = 0;
  if (!checked_geometry(z_dims, x_strides, &element_count) ||
      !checked_geometry(z_dims, b_strides, &(uint32_t){0}))
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  struct PointwiseModuleCache *entry = NULL;
  cudnnStatus_t status = ensure_kernel(&entry);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;

  uint64_t block_count =
      ((uint64_t)element_count + POINTWISE_BLOCK_SIZE - 1u) /
      POINTWISE_BLOCK_SIZE;
  if (block_count > entry->max_grid_x)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;

  CUdeviceptr x_arg = x;
  CUdeviceptr b_arg = b;
  CUdeviceptr z_arg = z;
  uint32_t count_arg = element_count;
  uint32_t n_arg = (uint32_t)z_dims[0];
  uint32_t c_arg = (uint32_t)z_dims[1];
  uint32_t h_arg = (uint32_t)z_dims[2];
  uint32_t w_arg = (uint32_t)z_dims[3];
  uint32_t xs_n = (uint32_t)x_strides[0];
  uint32_t xs_c = (uint32_t)x_strides[1];
  uint32_t xs_h = (uint32_t)x_strides[2];
  uint32_t xs_w = (uint32_t)x_strides[3];
  uint32_t bs_n = (uint32_t)b_strides[0];
  uint32_t bs_c = (uint32_t)b_strides[1];
  uint32_t bs_h = (uint32_t)b_strides[2];
  uint32_t bs_w = (uint32_t)b_strides[3];
  uint32_t mode_arg = (uint32_t)kind;
  float alpha1_arg = alpha1;
  float alpha2_arg = alpha2;
  float lower_arg = relu_lower_clip;
  float upper_arg = relu_upper_clip;
  float slope_arg = relu_lower_slope;
  uint32_t propagate_arg = (uint32_t)nan_propagation;
  void *parameters[] = {
      &x_arg,     &b_arg,       &z_arg,       &count_arg,
      &n_arg,     &c_arg,       &h_arg,       &w_arg,
      &xs_n,      &xs_c,        &xs_h,        &xs_w,
      &bs_n,      &bs_c,        &bs_h,        &bs_w,
      &mode_arg,  &alpha1_arg,  &alpha2_arg,  &lower_arg,
      &upper_arg, &slope_arg,   &propagate_arg};
  CUresult result = cuLaunchKernel(
      entry->function, (unsigned int)block_count, 1, 1, POINTWISE_BLOCK_SIZE, 1, 1,
      0, (CUstream)stream, parameters, NULL);
  return map_driver_error(result);
}
