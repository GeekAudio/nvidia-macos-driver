#define _DARWIN_C_SOURCE 1
#include "cuda_subset.h"
#include "cudnn_api_lock.h"
#include "cudnn_error_internal.h"
#include "cudnn_pooling_internal.h"
#include "kernels/cudnn/spatial_transformer_f32_abi.h"

#include <dlfcn.h>
#include <limits.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define NVK_CUDNN_ST_KERNEL_ENV "NVK_CUDNN_SPATIAL_TRANSFORMER_CUBIN"
#define NVK_CUDNN_ST_MAX_ELEMENTS UINT64_C(0x80000000)
#define NVK_CUDNN_ST_MAX_CHANNELS_BACKWARD 1024u

struct cudnnSpatialTransformerStruct {
  pthread_t owner;
  cudnnSamplerType_t sampler_type;
  cudnnDataType_t data_type;
  int n, c, h, w;
  bool configured;
  struct cudnnSpatialTransformerStruct *next;
};

struct st_module_cache {
  CUcontext context;
  unsigned long long context_id;
  CUmodule module;
  CUfunction grid_forward;
  CUfunction grid_backward;
  CUfunction sampler_forward;
  CUfunction sampler_forward_f16;
  CUfunction sampler_forward_bf16;
  CUfunction sampler_backward_init;
  CUfunction sampler_backward;
  CUfunction sampler_backward_f16;
  CUfunction sampler_backward_bf16;
  CUfunction sampler_backward_dx_f16;
  CUfunction sampler_backward_dx_bf16;
  uint32_t max_grid_x;
  uint32_t max_threads_per_block;
  struct st_module_cache *next;
};

static cudnnSpatialTransformerDescriptor_t g_st_descriptors;
static struct st_module_cache *g_st_modules;

static cudnnStatus_t st_map_driver_error(CUresult result) {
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
    return CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH;
  case CUDA_ERROR_FILE_NOT_FOUND:
  case CUDA_ERROR_INVALID_VALUE:
  case CUDA_ERROR_INVALID_HANDLE:
  case CUDA_ERROR_NOT_FOUND:
    return CUDNN_STATUS_BAD_PARAM;
  default:
    return CUDNN_STATUS_EXECUTION_FAILED_CUDA_DRIVER;
  }
}

static cudnnSpatialTransformerDescriptor_t
st_find_descriptor(cudnnSpatialTransformerDescriptor_t candidate) {
  for (cudnnSpatialTransformerDescriptor_t item = g_st_descriptors; item;
       item = item->next)
    if (item == candidate)
      return item;
  return NULL;
}

static cudnnStatus_t st_validate_descriptor(
    cudnnSpatialTransformerDescriptor_t candidate,
    cudnnSpatialTransformerDescriptor_t *descriptor_out) {
  cudnnStatus_t status = nvk_cudnn_pooling_internal_require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  cudnnSpatialTransformerDescriptor_t descriptor =
      st_find_descriptor(candidate);
  if (!descriptor || !pthread_equal(descriptor->owner, pthread_self()))
    return CUDNN_STATUS_BAD_PARAM;
  if (descriptor_out)
    *descriptor_out = descriptor;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t st_validate_configured_descriptor(
    cudnnSpatialTransformerDescriptor_t candidate,
    cudnnSpatialTransformerDescriptor_t *descriptor_out) {
  cudnnStatus_t status = st_validate_descriptor(candidate, descriptor_out);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (!candidate->configured)
    return CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED;
  return CUDNN_STATUS_SUCCESS;
}

static bool st_find_kernel_path(char *path, size_t capacity) {
  const char *override = getenv(NVK_CUDNN_ST_KERNEL_ENV);
  if (override && *override) {
    int length = snprintf(path, capacity, "%s", override);
    return length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0;
  }

  Dl_info info;
  char library_path[PATH_MAX];
  if (dladdr((const void *)(uintptr_t)cudnnSpatialTfGridGeneratorForward,
             &info) == 0 ||
      !info.dli_fname || strlen(info.dli_fname) >= sizeof(library_path))
    return false;
  memcpy(library_path, info.dli_fname, strlen(info.dli_fname) + 1u);
  char *slash = strrchr(library_path, '/');
  if (!slash)
    return false;
  *slash = '\0';

  static const char *const candidates[] = {
      "../kernels/cudnn/spatial_transformer_f32.sm_86.cubin",
      "../../kernels/cudnn/spatial_transformer_f32.sm_86.cubin",
      "../cuda/kernels/cudnn/spatial_transformer_f32.sm_86.cubin",
      "kernels/cudnn/spatial_transformer_f32.sm_86.cubin",
      "../share/nvk-cuda/kernels/cudnn/spatial_transformer_f32.sm_86.cubin"};
  for (size_t index = 0; index < sizeof(candidates) / sizeof(candidates[0]);
       ++index) {
    int length = snprintf(path, capacity, "%s/%s", library_path,
                          candidates[index]);
    if (length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0)
      return true;
  }
  return false;
}

static void st_discard_destroyed_contexts(void) {
  struct st_module_cache **link = &g_st_modules;
  while (*link) {
    struct st_module_cache *entry = *link;
    unsigned long long live_id = 0;
    CUresult result = cuCtxGetId(entry->context, &live_id);
    if (result == CUDA_ERROR_INVALID_CONTEXT ||
        result == CUDA_ERROR_INVALID_HANDLE ||
        (result == CUDA_SUCCESS && live_id != entry->context_id)) {
      *link = entry->next;
      free(entry);
      continue;
    }
    link = &entry->next;
  }
}

static cudnnStatus_t st_validate_kernel_abi(CUfunction function,
                                           size_t expected_size) {
  uint32_t parameter_count = 0;
  size_t parameter_offset = 0, parameter_size = 0;
  CUresult result = nvkCuFunctionGetParameterCount(function, &parameter_count);
  if (result == CUDA_SUCCESS && parameter_count == 1)
    result = cuFuncGetParamInfo(function, 0, &parameter_offset,
                                &parameter_size);
  if (result != CUDA_SUCCESS)
    return st_map_driver_error(result);
  if (parameter_count != 1 || parameter_offset != 0 ||
      parameter_size != expected_size)
    return CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t st_ensure_kernels(struct st_module_cache **cache_out) {
  if (!cache_out)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  *cache_out = NULL;

  CUcontext context = NULL;
  CUresult result = cuCtxGetCurrent(&context);
  if (result != CUDA_SUCCESS)
    return st_map_driver_error(result);
  if (!context)
    return CUDNN_STATUS_NOT_INITIALIZED;
  unsigned long long context_id = 0;
  result = cuCtxGetId(context, &context_id);
  if (result != CUDA_SUCCESS)
    return st_map_driver_error(result);

  st_discard_destroyed_contexts();
  for (struct st_module_cache *entry = g_st_modules; entry;
       entry = entry->next) {
    if (entry->context == context && entry->context_id == context_id) {
      *cache_out = entry;
      return CUDNN_STATUS_SUCCESS;
    }
  }

  CUdevice device = 0;
  result = cuCtxGetDevice(&device);
  if (result != CUDA_SUCCESS)
    return st_map_driver_error(result);
  int max_grid_x = 0, max_threads_per_block = 0;
  result = cuDeviceGetAttribute(&max_grid_x,
                                CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, device);
  if (result == CUDA_SUCCESS)
    result = cuDeviceGetAttribute(&max_threads_per_block,
                                  CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                                  device);
  if (result != CUDA_SUCCESS)
    return st_map_driver_error(result);
  if (max_grid_x <= 0 ||
      max_threads_per_block <
          (int)NVK_CUDNN_SPATIAL_TRANSFORMER_BLOCK_SIZE)
    return CUDNN_STATUS_NOT_SUPPORTED;

  char path[PATH_MAX];
  if (!st_find_kernel_path(path, sizeof(path)))
    return CUDNN_STATUS_NOT_SUPPORTED;
  struct st_module_cache *entry = calloc(1, sizeof(*entry));
  if (!entry)
    return CUDNN_STATUS_INTERNAL_ERROR_HOST_ALLOCATION_FAILED;
  result = cuModuleLoad(&entry->module, path);
  if (result != CUDA_SUCCESS)
    goto module_load_failed;
#define ST_GET_FUNCTION(field, name, size)                                      \
  do {                                                                          \
    result = cuModuleGetFunction(&entry->field, entry->module, name);            \
    if (result != CUDA_SUCCESS)                                                  \
      goto module_load_failed_with_module;                                       \
    cudnnStatus_t abi_status = st_validate_kernel_abi(entry->field, size);        \
    if (abi_status != CUDNN_STATUS_SUCCESS) {                                    \
      (void)cuModuleUnload(entry->module);                                       \
      free(entry);                                                              \
      return abi_status;                                                        \
    }                                                                           \
  } while (0)
  ST_GET_FUNCTION(grid_forward, "nvk_cudnn_st_grid_forward_f32_v1",
                  sizeof(nvk_cudnn_st_grid_params));
  ST_GET_FUNCTION(grid_backward, "nvk_cudnn_st_grid_backward_f32_v1",
                  sizeof(nvk_cudnn_st_grid_params));
  ST_GET_FUNCTION(sampler_forward, "nvk_cudnn_st_sampler_forward_f32_v1",
                  sizeof(nvk_cudnn_st_sampler_forward_params));
  ST_GET_FUNCTION(sampler_forward_f16, "nvk_cudnn_st_sampler_forward_f16_v1",
                  sizeof(nvk_cudnn_st_sampler_forward_params));
  ST_GET_FUNCTION(sampler_forward_bf16,
                  "nvk_cudnn_st_sampler_forward_bf16_v1",
                  sizeof(nvk_cudnn_st_sampler_forward_params));
  ST_GET_FUNCTION(sampler_backward_init,
                  "nvk_cudnn_st_sampler_backward_init_f32_v1",
                  sizeof(nvk_cudnn_st_sampler_backward_params));
  ST_GET_FUNCTION(sampler_backward, "nvk_cudnn_st_sampler_backward_f32_v1",
                  sizeof(nvk_cudnn_st_sampler_backward_params));
  ST_GET_FUNCTION(sampler_backward_f16,
                  "nvk_cudnn_st_sampler_backward_f16_v1",
                  sizeof(nvk_cudnn_st_sampler_backward_params));
  ST_GET_FUNCTION(sampler_backward_bf16,
                  "nvk_cudnn_st_sampler_backward_bf16_v1",
                  sizeof(nvk_cudnn_st_sampler_backward_params));
  ST_GET_FUNCTION(sampler_backward_dx_f16,
                  "nvk_cudnn_st_sampler_backward_dx_f16_v1",
                  sizeof(nvk_cudnn_st_sampler_backward_params));
  ST_GET_FUNCTION(sampler_backward_dx_bf16,
                  "nvk_cudnn_st_sampler_backward_dx_bf16_v1",
                  sizeof(nvk_cudnn_st_sampler_backward_params));
#undef ST_GET_FUNCTION

  entry->context = context;
  entry->context_id = context_id;
  entry->max_grid_x = (uint32_t)max_grid_x;
  entry->max_threads_per_block = (uint32_t)max_threads_per_block;
  entry->next = g_st_modules;
  g_st_modules = entry;
  *cache_out = entry;
  return CUDNN_STATUS_SUCCESS;

module_load_failed_with_module:
  (void)cuModuleUnload(entry->module);
module_load_failed: {
  cudnnStatus_t status = st_map_driver_error(result);
  free(entry);
  return status;
}
}

static cudnnStatus_t st_launch(struct st_module_cache *cache,
                               CUfunction function, const void *params,
                               uint64_t work_items, cudaStream_t stream) {
  if (!cache || !function || !params || work_items == 0)
    return CUDNN_STATUS_BAD_PARAM;
  if (cache->max_threads_per_block <
      NVK_CUDNN_SPATIAL_TRANSFORMER_BLOCK_SIZE)
    return CUDNN_STATUS_NOT_SUPPORTED;
  uint64_t blocks =
      (work_items + NVK_CUDNN_SPATIAL_TRANSFORMER_BLOCK_SIZE - 1u) /
      NVK_CUDNN_SPATIAL_TRANSFORMER_BLOCK_SIZE;
  if (blocks > cache->max_grid_x)
    blocks = cache->max_grid_x;
  if (blocks == 0)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  void *arguments[] = {(void *)params};
  return st_map_driver_error(cuLaunchKernel(
      function, (unsigned int)blocks, 1, 1,
      NVK_CUDNN_SPATIAL_TRANSFORMER_BLOCK_SIZE, 1, 1, 0, (CUstream)stream,
      arguments, NULL));
}

static bool st_checked_elements(uint64_t a, uint64_t b, uint64_t c,
                                uint64_t *out) {
  if (!out || !a || !b || !c || a > UINT64_MAX / b)
    return false;
  uint64_t first = a * b;
  if (first > UINT64_MAX / c)
    return false;
  *out = first * c;
  return *out <= NVK_CUDNN_ST_MAX_ELEMENTS &&
         *out <= SIZE_MAX / sizeof(float);
}

static bool st_checked_bytes(uint64_t elements, size_t element_bytes,
                             size_t *bytes) {
  if (!bytes || !element_bytes || elements > SIZE_MAX / element_bytes)
    return false;
  *bytes = (size_t)elements * element_bytes;
  return true;
}

static size_t st_data_type_bytes(cudnnDataType_t type) {
  return nvk_cudnn_float_storage_bytes(type);
}

static bool st_valid_data_type(cudnnDataType_t type) {
  switch (type) {
  case CUDNN_DATA_FLOAT:
  case CUDNN_DATA_DOUBLE:
  case CUDNN_DATA_HALF:
  case CUDNN_DATA_INT8:
  case CUDNN_DATA_INT32:
  case CUDNN_DATA_INT8x4:
  case CUDNN_DATA_UINT8:
  case CUDNN_DATA_UINT8x4:
  case CUDNN_DATA_INT8x32:
  case CUDNN_DATA_BFLOAT16:
  case CUDNN_DATA_INT64:
  case CUDNN_DATA_BOOLEAN:
  case CUDNN_DATA_FP8_E4M3:
  case CUDNN_DATA_FP8_E5M2:
  case CUDNN_DATA_FAST_FLOAT_FOR_FP8:
  case CUDNN_DATA_FP8_E8M0:
  case CUDNN_DATA_FP4_E2M1:
  case CUDNN_DATA_INT4:
  case CUDNN_DATA_UINT4:
  case CUDNN_DATA_UINT32:
  case CUDNN_DATA_COMPLEX_FP32:
  case CUDNN_DATA_COMPLEX_FP64:
  case CUDNN_DATA_BYTE_BOOLEAN:
  case CUDNN_DATA_FP8_E5M3:
    return true;
  default:
    return false;
  }
}

static cudnnStatus_t st_validate_tensor(
    cudnnTensorDescriptor_t desc, cudnnDataType_t expected_type,
    nvk_cudnn_pooling_tensor_view *view, size_t *span) {
  cudnnStatus_t status =
      nvk_cudnn_pooling_internal_tensor_view(desc, view);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (view->rank != 4)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  if (view->data_type != expected_type)
    return CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
  if (view->format != CUDNN_TENSOR_NCHW &&
      view->format != CUDNN_TENSOR_NHWC)
    return CUDNN_STATUS_NOT_SUPPORTED_LAYOUT;
  static const uint32_t axes[4] = {0u, 1u, 3u, 4u};
  for (size_t axis = 0; axis < 4u; ++axis) {
    if (view->dimensions[axes[axis]] <= 0 || view->strides[axes[axis]] <= 0)
      return CUDNN_STATUS_BAD_PARAM;
  }
  return nvk_cudnn_pooling_internal_tensor_span(desc, true, span);
}

static void st_copy_strides(uint32_t output[4],
                            const nvk_cudnn_pooling_tensor_view *view) {
  static const uint32_t axes[4] = {0u, 1u, 3u, 4u};
  for (size_t axis = 0; axis < 4u; ++axis)
    output[axis] = (uint32_t)view->strides[axes[axis]];
}

static bool st_tensor_dims_equal(const nvk_cudnn_pooling_tensor_view *view,
                                 int n, int c, int h, int w) {
  return view->dimensions[0] == n && view->dimensions[1] == c &&
         view->dimensions[3] == h && view->dimensions[4] == w;
}

static cudnnStatus_t st_validate_pointer(const void *pointer, size_t bytes,
                                         size_t alignment) {
  if (!pointer)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  if (!alignment || ((uintptr_t)pointer % alignment) != 0)
    return CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER;
  return nvk_cudnn_pooling_internal_validate_device_span(pointer, bytes);
}

static bool st_overlaps_any(const void *pointer, size_t size,
                            const void *const *others,
                            const size_t *other_sizes, size_t count) {
  for (size_t i = 0; i < count; ++i)
    if (nvk_cudnn_pooling_internal_ranges_overlap(
            pointer, size, others[i], other_sizes[i]))
      return true;
  return false;
}

static cudnnStatus_t st_get_stream_and_kernels(
    cudnnHandle_t handle, cudaStream_t *stream_out,
    struct st_module_cache **cache_out) {
  cudnnStatus_t status = cudnnGetStream(handle, stream_out);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  return st_ensure_kernels(cache_out);
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnCreateSpatialTransformerDescriptor(
    cudnnSpatialTransformerDescriptor_t *out) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = nvk_cudnn_pooling_internal_require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (!out) {
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    goto done;
  }
  *out = NULL;
  cudnnSpatialTransformerDescriptor_t descriptor =
      (cudnnSpatialTransformerDescriptor_t)calloc(1, sizeof(*descriptor));
  if (!descriptor) {
    status = CUDNN_STATUS_ALLOC_FAILED;
    goto done;
  }
  descriptor->owner = pthread_self();
  descriptor->next = g_st_descriptors;
  g_st_descriptors = descriptor;
  *out = descriptor;
  status = CUDNN_STATUS_SUCCESS;
done:
  nvk_cudnn_error_record(status, "cudnnCreateSpatialTransformerDescriptor",
                         NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSetSpatialTransformerNdDescriptor(
    cudnnSpatialTransformerDescriptor_t candidate,
    cudnnSamplerType_t sampler_type, cudnnDataType_t data_type, int nb_dims,
    const int dim_a[]) {
  NVK_CUDNN_API_GUARD();
  cudnnSpatialTransformerDescriptor_t descriptor = NULL;
  cudnnStatus_t status = st_validate_descriptor(candidate, &descriptor);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (!dim_a) {
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    goto done;
  }
  if (sampler_type != CUDNN_SAMPLER_BILINEAR) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  if (!st_valid_data_type(data_type)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  if (data_type != CUDNN_DATA_FLOAT && data_type != CUDNN_DATA_HALF &&
      data_type != CUDNN_DATA_BFLOAT16) {
    status = CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
    goto done;
  }
  if (nb_dims != 4) {
    status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    goto done;
  }
  uint64_t grid_elements = 0, tensor_elements = 0;
  if (dim_a[0] <= 0 || dim_a[1] <= 0 || dim_a[2] <= 0 || dim_a[3] <= 0) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  if (!st_checked_elements((uint32_t)dim_a[0], (uint32_t)dim_a[2],
                           (uint32_t)dim_a[3], &grid_elements) ||
      !st_checked_elements((uint32_t)dim_a[0], (uint32_t)dim_a[1],
                           (uint32_t)dim_a[2] * (uint64_t)(uint32_t)dim_a[3],
                           &tensor_elements) ||
      grid_elements > NVK_CUDNN_ST_MAX_ELEMENTS / 2u ||
      (uint64_t)(uint32_t)dim_a[0] * 6u > NVK_CUDNN_ST_MAX_ELEMENTS) {
    status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    goto done;
  }
  (void)grid_elements;
  (void)tensor_elements;
  descriptor->sampler_type = sampler_type;
  descriptor->data_type = data_type;
  descriptor->n = dim_a[0];
  descriptor->c = dim_a[1];
  descriptor->h = dim_a[2];
  descriptor->w = dim_a[3];
  descriptor->configured = true;
  status = CUDNN_STATUS_SUCCESS;
done:
  nvk_cudnn_error_record(status, "cudnnSetSpatialTransformerNdDescriptor",
                         NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnDestroySpatialTransformerDescriptor(
    cudnnSpatialTransformerDescriptor_t candidate) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = nvk_cudnn_pooling_internal_require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  cudnnSpatialTransformerDescriptor_t descriptor =
      st_find_descriptor(candidate);
  if (!descriptor || !pthread_equal(descriptor->owner, pthread_self())) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  cudnnSpatialTransformerDescriptor_t *link = &g_st_descriptors;
  while (*link && *link != descriptor)
    link = &(*link)->next;
  *link = descriptor->next;
  free(descriptor);
  status = CUDNN_STATUS_SUCCESS;
done:
  nvk_cudnn_error_record(status, "cudnnDestroySpatialTransformerDescriptor",
                         NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSpatialTfGridGeneratorForward(
    cudnnHandle_t handle, const cudnnSpatialTransformerDescriptor_t candidate,
    const void *theta, void *grid) {
  NVK_CUDNN_API_GUARD();
  cudnnSpatialTransformerDescriptor_t descriptor = NULL;
  cudnnStatus_t status =
      nvk_cudnn_pooling_internal_validate_handle(handle);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = st_validate_configured_descriptor(
      (cudnnSpatialTransformerDescriptor_t)candidate, &descriptor);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (!theta || !grid) {
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    goto done;
  }
  uint64_t pixel_count = 0;
  if (!st_checked_elements((uint32_t)descriptor->n,
                           (uint32_t)descriptor->h,
                           (uint32_t)descriptor->w, &pixel_count)) {
    status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    goto done;
  }
  size_t theta_bytes = 0, grid_bytes = 0;
  if (!st_checked_bytes((uint64_t)(uint32_t)descriptor->n * 6u,
                        sizeof(float), &theta_bytes) ||
      !st_checked_bytes(pixel_count * 2u, sizeof(float), &grid_bytes)) {
    status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    goto done;
  }
  status = st_validate_pointer(theta, theta_bytes, sizeof(float));
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = st_validate_pointer(grid, grid_bytes, sizeof(float));
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (nvk_cudnn_pooling_internal_ranges_overlap(theta, theta_bytes, grid,
                                                 grid_bytes)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  cudaStream_t stream = NULL;
  struct st_module_cache *cache = NULL;
  status = st_get_stream_and_kernels(handle, &stream, &cache);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  nvk_cudnn_st_grid_params params = {0};
  params.theta = (uint64_t)(uintptr_t)theta;
  params.grid = (uint64_t)(uintptr_t)grid;
  params.n = (uint32_t)descriptor->n;
  params.h = (uint32_t)descriptor->h;
  params.w = (uint32_t)descriptor->w;
  status = st_launch(cache, cache->grid_forward, &params, pixel_count, stream);
done:
  nvk_cudnn_error_record(status, "cudnnSpatialTfGridGeneratorForward", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSpatialTfGridGeneratorBackward(
    cudnnHandle_t handle, const cudnnSpatialTransformerDescriptor_t candidate,
    const void *dgrid, void *dtheta) {
  NVK_CUDNN_API_GUARD();
  cudnnSpatialTransformerDescriptor_t descriptor = NULL;
  cudnnStatus_t status =
      nvk_cudnn_pooling_internal_validate_handle(handle);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = st_validate_configured_descriptor(
      (cudnnSpatialTransformerDescriptor_t)candidate, &descriptor);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (!dgrid || !dtheta) {
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    goto done;
  }
  uint64_t pixel_count = 0;
  if (!st_checked_elements((uint32_t)descriptor->n,
                           (uint32_t)descriptor->h,
                           (uint32_t)descriptor->w, &pixel_count)) {
    status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    goto done;
  }
  size_t dgrid_bytes = 0, dtheta_bytes = 0;
  if (!st_checked_bytes(pixel_count * 2u, sizeof(float), &dgrid_bytes) ||
      !st_checked_bytes((uint64_t)(uint32_t)descriptor->n * 6u,
                        sizeof(float), &dtheta_bytes)) {
    status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    goto done;
  }
  status = st_validate_pointer(dgrid, dgrid_bytes, sizeof(float));
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = st_validate_pointer(dtheta, dtheta_bytes, sizeof(float));
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (nvk_cudnn_pooling_internal_ranges_overlap(dgrid, dgrid_bytes, dtheta,
                                                 dtheta_bytes)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  cudaStream_t stream = NULL;
  struct st_module_cache *cache = NULL;
  status = st_get_stream_and_kernels(handle, &stream, &cache);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  nvk_cudnn_st_grid_params params = {0};
  params.theta = (uint64_t)(uintptr_t)dtheta;
  params.grid = (uint64_t)(uintptr_t)dgrid;
  params.n = (uint32_t)descriptor->n;
  params.h = (uint32_t)descriptor->h;
  params.w = (uint32_t)descriptor->w;
  status = st_launch(cache, cache->grid_backward, &params,
                     (uint64_t)(uint32_t)descriptor->n * 6u, stream);
done:
  nvk_cudnn_error_record(status, "cudnnSpatialTfGridGeneratorBackward", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSpatialTfSamplerForward(
    cudnnHandle_t handle, cudnnSpatialTransformerDescriptor_t candidate,
    const void *alpha, const cudnnTensorDescriptor_t x_desc, const void *x,
    const void *grid, const void *beta, cudnnTensorDescriptor_t y_desc,
    void *y) {
  NVK_CUDNN_API_GUARD();
  cudnnSpatialTransformerDescriptor_t descriptor = NULL;
  cudnnStatus_t status =
      nvk_cudnn_pooling_internal_validate_handle(handle);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = st_validate_configured_descriptor(candidate, &descriptor);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (!alpha || !x_desc || !x || !grid || !beta || !y_desc || !y) {
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    goto done;
  }
  float alpha_value = 0.0f, beta_value = 0.0f;
  memcpy(&alpha_value, alpha, sizeof(alpha_value));
  memcpy(&beta_value, beta, sizeof(beta_value));

  nvk_cudnn_pooling_tensor_view x_view, y_view;
  size_t x_span = 0, y_span = 0;
  status = st_validate_tensor((cudnnTensorDescriptor_t)x_desc,
                              descriptor->data_type, &x_view, &x_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = st_validate_tensor(y_desc, descriptor->data_type, &y_view, &y_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (!st_tensor_dims_equal(&x_view, descriptor->n, descriptor->c,
                            descriptor->h, descriptor->w) ||
      !st_tensor_dims_equal(&y_view, descriptor->n, descriptor->c,
                            descriptor->h, descriptor->w)) {
    status = CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    goto done;
  }
  uint64_t pixels = 0, elements = 0;
  if (!st_checked_elements((uint32_t)descriptor->n,
                           (uint32_t)descriptor->h,
                           (uint32_t)descriptor->w, &pixels) ||
      !st_checked_elements((uint32_t)descriptor->n,
                           (uint32_t)descriptor->c,
                           (uint64_t)(uint32_t)descriptor->h *
                               (uint32_t)descriptor->w,
                           &elements)) {
    status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    goto done;
  }
  size_t grid_bytes = 0;
  if (!st_checked_bytes(pixels * 2u, sizeof(float), &grid_bytes)) {
    status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    goto done;
  }
  status = st_validate_pointer(x, x_span,
                               st_data_type_bytes(descriptor->data_type));
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = st_validate_pointer(y, y_span,
                               st_data_type_bytes(descriptor->data_type));
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = st_validate_pointer(grid, grid_bytes, sizeof(float));
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (st_overlaps_any(y, y_span, (const void *const[]){x, grid},
                      (const size_t[]){x_span, grid_bytes}, 2u)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }

  cudaStream_t stream = NULL;
  struct st_module_cache *cache = NULL;
  status = st_get_stream_and_kernels(handle, &stream, &cache);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  nvk_cudnn_st_sampler_forward_params params = {0};
  params.x = (uint64_t)(uintptr_t)x;
  params.grid = (uint64_t)(uintptr_t)grid;
  params.y = (uint64_t)(uintptr_t)y;
  params.n = (uint32_t)descriptor->n;
  params.c = (uint32_t)descriptor->c;
  params.h = (uint32_t)descriptor->h;
  params.w = (uint32_t)descriptor->w;
  st_copy_strides(params.x_strides, &x_view);
  st_copy_strides(params.y_strides, &y_view);
  params.alpha = alpha_value;
  params.beta = beta_value;
  CUfunction sampler_forward = cache->sampler_forward;
  if (descriptor->data_type == CUDNN_DATA_HALF)
    sampler_forward = cache->sampler_forward_f16;
  else if (descriptor->data_type == CUDNN_DATA_BFLOAT16)
    sampler_forward = cache->sampler_forward_bf16;
  status = st_launch(cache, sampler_forward, &params, elements, stream);
done:
  nvk_cudnn_error_record(status, "cudnnSpatialTfSamplerForward", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSpatialTfSamplerBackward(
    cudnnHandle_t handle, cudnnSpatialTransformerDescriptor_t candidate,
    const void *alpha, const cudnnTensorDescriptor_t x_desc, const void *x,
    const void *beta, const cudnnTensorDescriptor_t dx_desc, void *dx,
    const void *alpha_dgrid, const cudnnTensorDescriptor_t dy_desc,
    const void *dy, const void *grid, const void *beta_dgrid, void *dgrid) {
  NVK_CUDNN_API_GUARD();
  cudnnSpatialTransformerDescriptor_t descriptor = NULL;
  cudnnStatus_t status =
      nvk_cudnn_pooling_internal_validate_handle(handle);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = st_validate_configured_descriptor(candidate, &descriptor);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (!alpha || !x_desc || !x || !beta || !dx_desc || !dx ||
      !alpha_dgrid || !dy_desc || !dy || !grid || !beta_dgrid || !dgrid) {
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    goto done;
  }
  if (descriptor->c > (int)NVK_CUDNN_ST_MAX_CHANNELS_BACKWARD) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }
  float alpha_dx_value = 0.0f, beta_dx_value = 0.0f;
  float alpha_dgrid_value = 0.0f, beta_dgrid_value = 0.0f;
  memcpy(&alpha_dx_value, alpha, sizeof(alpha_dx_value));
  memcpy(&beta_dx_value, beta, sizeof(beta_dx_value));
  memcpy(&alpha_dgrid_value, alpha_dgrid, sizeof(alpha_dgrid_value));
  memcpy(&beta_dgrid_value, beta_dgrid, sizeof(beta_dgrid_value));

  nvk_cudnn_pooling_tensor_view x_view, dx_view, dy_view;
  size_t x_span = 0, dx_span = 0, dy_span = 0;
  status = st_validate_tensor((cudnnTensorDescriptor_t)x_desc,
                              descriptor->data_type, &x_view, &x_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = st_validate_tensor(dx_desc, descriptor->data_type, &dx_view,
                              &dx_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = st_validate_tensor((cudnnTensorDescriptor_t)dy_desc,
                              descriptor->data_type, &dy_view, &dy_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (!st_tensor_dims_equal(&x_view, descriptor->n, descriptor->c,
                            descriptor->h, descriptor->w) ||
      !st_tensor_dims_equal(&dx_view, descriptor->n, descriptor->c,
                            descriptor->h, descriptor->w) ||
      !st_tensor_dims_equal(&dy_view, descriptor->n, descriptor->c,
                            descriptor->h, descriptor->w)) {
    status = CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    goto done;
  }
  uint64_t pixels = 0, elements = 0;
  if (!st_checked_elements((uint32_t)descriptor->n,
                           (uint32_t)descriptor->h,
                           (uint32_t)descriptor->w, &pixels) ||
      !st_checked_elements((uint32_t)descriptor->n,
                           (uint32_t)descriptor->c,
                           (uint64_t)(uint32_t)descriptor->h *
                               (uint32_t)descriptor->w,
                           &elements)) {
    status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    goto done;
  }
  size_t grid_bytes = 0;
  if (!st_checked_bytes(pixels * 2u, sizeof(float), &grid_bytes)) {
    status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    goto done;
  }
  status = st_validate_pointer(x, x_span,
                               st_data_type_bytes(descriptor->data_type));
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = st_validate_pointer(dx, dx_span,
                               st_data_type_bytes(descriptor->data_type));
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = st_validate_pointer(dy, dy_span,
                               st_data_type_bytes(descriptor->data_type));
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = st_validate_pointer(grid, grid_bytes, sizeof(float));
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = st_validate_pointer(dgrid, grid_bytes, sizeof(float));
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  const void *inputs[] = {x, dy, grid};
  const size_t input_sizes[] = {x_span, dy_span, grid_bytes};
  if (st_overlaps_any(dx, dx_span, inputs, input_sizes, 3u) ||
      st_overlaps_any(dgrid, grid_bytes, inputs, input_sizes, 3u) ||
      nvk_cudnn_pooling_internal_ranges_overlap(dx, dx_span, dgrid,
                                                grid_bytes)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }

  cudaStream_t stream = NULL;
  struct st_module_cache *cache = NULL;
  status = st_get_stream_and_kernels(handle, &stream, &cache);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  nvk_cudnn_st_sampler_backward_params params = {0};
  params.x = (uint64_t)(uintptr_t)x;
  params.dx = (uint64_t)(uintptr_t)dx;
  params.dy = (uint64_t)(uintptr_t)dy;
  params.grid = (uint64_t)(uintptr_t)grid;
  params.dgrid = (uint64_t)(uintptr_t)dgrid;
  params.n = (uint32_t)descriptor->n;
  params.c = (uint32_t)descriptor->c;
  params.h = (uint32_t)descriptor->h;
  params.w = (uint32_t)descriptor->w;
  st_copy_strides(params.x_strides, &x_view);
  st_copy_strides(params.dx_strides, &dx_view);
  st_copy_strides(params.dy_strides, &dy_view);
  params.alpha_dx = alpha_dx_value;
  params.beta_dx = beta_dx_value;
  params.alpha_dgrid = alpha_dgrid_value;
  params.beta_dgrid = beta_dgrid_value;
  if (descriptor->data_type == CUDNN_DATA_FLOAT) {
    status = st_launch(cache, cache->sampler_backward_init, &params, elements,
                       stream);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
    status = st_launch(cache, cache->sampler_backward, &params, pixels,
                       stream);
  } else {
    CUfunction sampler_backward = descriptor->data_type == CUDNN_DATA_HALF
                                      ? cache->sampler_backward_f16
                                      : cache->sampler_backward_bf16;
    CUfunction sampler_backward_dx = descriptor->data_type == CUDNN_DATA_HALF
                                         ? cache->sampler_backward_dx_f16
                                         : cache->sampler_backward_dx_bf16;
    status = st_launch(cache, sampler_backward_dx, &params, elements, stream);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
    status = st_launch(cache, sampler_backward, &params, pixels, stream);
  }
done:
  nvk_cudnn_error_record(status, "cudnnSpatialTfSamplerBackward", NULL);
  return status;
}
