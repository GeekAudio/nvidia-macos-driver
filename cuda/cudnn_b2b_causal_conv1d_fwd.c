#define _DARWIN_C_SOURCE 1
#include "cuda_subset.h"
#include "cudnn_error_internal.h"
#include "cudnn_pooling_internal.h"
#include "include/cudnn_subquadratic_ops.h"
#include "kernels/cudnn/b2b_causal_conv1d_f32_abi.h"

#include <dlfcn.h>
#include <limits.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define NVK_B2B_CAUSAL_CUBIN_ENV "NVK_CUDNN_B2B_CAUSAL_CONV1D_CUBIN"
#define NVK_B2B_CAUSAL_MAX_ELEMENTS UINT64_C(0x80000000)
#define NVK_B2B_CAUSAL_VERSION ((size_t)92801)

struct b2b_causal_module_cache {
  CUcontext context;
  unsigned long long context_id;
  CUmodule module;
  CUfunction forward;
  uint32_t max_grid_x;
  struct b2b_causal_module_cache *next;
};

static struct b2b_causal_module_cache *g_b2b_causal_modules;
static pthread_mutex_t g_b2b_causal_modules_lock = PTHREAD_MUTEX_INITIALIZER;

static cudnnStatus_t b2b_causal_map_driver_error(CUresult result) {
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

static bool b2b_causal_checked_product(uint64_t a, uint64_t b,
                                       uint64_t *product) {
  if (!product || a == 0 || b == 0 || a > UINT64_MAX / b)
    return false;
  *product = a * b;
  return *product <= NVK_B2B_CAUSAL_MAX_ELEMENTS &&
         *product <= SIZE_MAX / sizeof(float);
}

static bool b2b_causal_find_kernel_path(char *path, size_t capacity) {
  const char *override = getenv(NVK_B2B_CAUSAL_CUBIN_ENV);
  if (override && *override) {
    const int length = snprintf(path, capacity, "%s", override);
    return length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0;
  }
  Dl_info info;
  char library_path[PATH_MAX];
  if (dladdr((const void *)(uintptr_t)cudnnB2BCausalConv1dForward, &info) == 0 ||
      !info.dli_fname || strlen(info.dli_fname) >= sizeof(library_path))
    return false;
  memcpy(library_path, info.dli_fname, strlen(info.dli_fname) + 1u);
  char *slash = strrchr(library_path, '/');
  if (!slash)
    return false;
  *slash = '\0';
  static const char *const candidates[] = {
      "../kernels/cudnn/b2b_causal_conv1d_f32.sm_86.cubin",
      "../../kernels/cudnn/b2b_causal_conv1d_f32.sm_86.cubin",
      "../cuda/kernels/cudnn/b2b_causal_conv1d_f32.sm_86.cubin",
      "kernels/cudnn/b2b_causal_conv1d_f32.sm_86.cubin",
      "../share/nvk-cuda/kernels/cudnn/b2b_causal_conv1d_f32.sm_86.cubin"};
  for (size_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); ++i) {
    const int length =
        snprintf(path, capacity, "%s/%s", library_path, candidates[i]);
    if (length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0)
      return true;
  }
  return false;
}

static void b2b_causal_discard_destroyed_contexts(void) {
  struct b2b_causal_module_cache **link = &g_b2b_causal_modules;
  while (*link) {
    struct b2b_causal_module_cache *entry = *link;
    unsigned long long live_id = 0;
    const CUresult result = cuCtxGetId(entry->context, &live_id);
    if (result == CUDA_ERROR_INVALID_CONTEXT ||
        result == CUDA_ERROR_INVALID_HANDLE ||
        (result == CUDA_SUCCESS && live_id != entry->context_id)) {
      *link = entry->next;
      free(entry);
    } else {
      link = &entry->next;
    }
  }
}

static cudnnStatus_t b2b_causal_validate_kernel_abi(CUfunction function) {
  uint32_t count = 0;
  size_t offset = 0, size = 0;
  CUresult result = nvkCuFunctionGetParameterCount(function, &count);
  if (result == CUDA_SUCCESS && count == 1)
    result = cuFuncGetParamInfo(function, 0, &offset, &size);
  if (result != CUDA_SUCCESS)
    return b2b_causal_map_driver_error(result);
  if (count != 1 || offset != 0 ||
      size != sizeof(nvk_cudnn_b2b_causal_conv1d_params))
    return CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t b2b_causal_get_module(
    struct b2b_causal_module_cache **cache_out) {
  if (!cache_out)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  *cache_out = NULL;
  CUcontext context = NULL;
  CUresult result = cuCtxGetCurrent(&context);
  if (result != CUDA_SUCCESS)
    return b2b_causal_map_driver_error(result);
  if (!context)
    return CUDNN_STATUS_NOT_INITIALIZED;
  unsigned long long context_id = 0;
  result = cuCtxGetId(context, &context_id);
  if (result != CUDA_SUCCESS)
    return b2b_causal_map_driver_error(result);

  pthread_mutex_lock(&g_b2b_causal_modules_lock);
  b2b_causal_discard_destroyed_contexts();
  for (struct b2b_causal_module_cache *entry = g_b2b_causal_modules; entry;
       entry = entry->next) {
    if (entry->context == context && entry->context_id == context_id) {
      *cache_out = entry;
      pthread_mutex_unlock(&g_b2b_causal_modules_lock);
      return CUDNN_STATUS_SUCCESS;
    }
  }

  CUdevice device = 0;
  int max_grid_x = 0, max_threads = 0;
  result = cuCtxGetDevice(&device);
  if (result == CUDA_SUCCESS)
    result = cuDeviceGetAttribute(&max_grid_x,
                                 CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, device);
  if (result == CUDA_SUCCESS)
    result = cuDeviceGetAttribute(&max_threads,
                                 CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                                 device);
  if (result != CUDA_SUCCESS) {
    pthread_mutex_unlock(&g_b2b_causal_modules_lock);
    return b2b_causal_map_driver_error(result);
  }
  if (max_grid_x <= 0 ||
      max_threads < (int)NVK_CUDNN_B2B_CAUSAL_CONV1D_BLOCK_SIZE) {
    pthread_mutex_unlock(&g_b2b_causal_modules_lock);
    return CUDNN_STATUS_NOT_SUPPORTED;
  }
  char path[PATH_MAX];
  if (!b2b_causal_find_kernel_path(path, sizeof(path))) {
    pthread_mutex_unlock(&g_b2b_causal_modules_lock);
    return CUDNN_STATUS_NOT_SUPPORTED;
  }
  struct b2b_causal_module_cache *entry = calloc(1, sizeof(*entry));
  if (!entry) {
    pthread_mutex_unlock(&g_b2b_causal_modules_lock);
    return CUDNN_STATUS_INTERNAL_ERROR_HOST_ALLOCATION_FAILED;
  }
  result = cuModuleLoad(&entry->module, path);
  if (result != CUDA_SUCCESS)
    goto load_failed;
  result = cuModuleGetFunction(
      &entry->forward, entry->module,
      "nvk_cudnn_b2b_causal_conv1d_forward_f32_v1");
  if (result != CUDA_SUCCESS)
    goto load_failed_with_module;
  {
    const cudnnStatus_t status = b2b_causal_validate_kernel_abi(entry->forward);
    if (status != CUDNN_STATUS_SUCCESS) {
      (void)cuModuleUnload(entry->module);
      free(entry);
      pthread_mutex_unlock(&g_b2b_causal_modules_lock);
      return status;
    }
  }
  entry->context = context;
  entry->context_id = context_id;
  entry->max_grid_x = (uint32_t)max_grid_x;
  entry->next = g_b2b_causal_modules;
  g_b2b_causal_modules = entry;
  *cache_out = entry;
  pthread_mutex_unlock(&g_b2b_causal_modules_lock);
  return CUDNN_STATUS_SUCCESS;

load_failed_with_module:
  (void)cuModuleUnload(entry->module);
load_failed: {
  const cudnnStatus_t status = b2b_causal_map_driver_error(result);
  free(entry);
  pthread_mutex_unlock(&g_b2b_causal_modules_lock);
  return status;
}
}

static cudnnStatus_t b2b_causal_validate_pointer(const void *pointer,
                                                size_t bytes) {
  if (!pointer)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  if (((uintptr_t)pointer & (sizeof(float) - 1u)) != 0)
    return CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER;
  return nvk_cudnn_pooling_internal_validate_device_span(pointer, bytes);
}

static bool b2b_causal_ranges_overlap(const void *left, size_t left_bytes,
                                     const void *right, size_t right_bytes) {
  return nvk_cudnn_pooling_internal_ranges_overlap(left, left_bytes, right,
                                                   right_bytes);
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnB2BCausalConv1dForward(
    cudaStream_t stream, const void *x, const void *weights_proj,
    const void *weights_mixer, const void *skip_bias, void *y, void *y_gated,
    int batch, int dim, int seq_len, int kernel_size_proj,
    int kernel_size_mixer, cudnnDataType_t data_type) {
  cudnnStatus_t status = CUDNN_STATUS_SUCCESS;
  if (cudnnGetVersion() != NVK_B2B_CAUSAL_VERSION) {
    status = CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH;
    goto done;
  }
  if (!x || !weights_proj || !weights_mixer || !skip_bias || !y || !y_gated) {
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    goto done;
  }
  if (data_type != CUDNN_DATA_FLOAT) {
    status = CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
    goto done;
  }
  if (batch <= 0 || dim <= 0 || seq_len <= 0 || kernel_size_proj < 2 ||
      kernel_size_proj > 32 || kernel_size_mixer < 2 ||
      kernel_size_mixer > 256) {
    status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    goto done;
  }

  uint64_t batch_dim = 0, output_count = 0, input_count = 0;
  uint64_t three_batch_dim = 0, three_dim = 0;
  uint64_t proj_weight_count = 0, mixer_weight_count = 0;
  if (!b2b_causal_checked_product((uint64_t)batch, (uint64_t)dim,
                                  &batch_dim) ||
      !b2b_causal_checked_product(batch_dim, (uint64_t)seq_len,
                                  &output_count) ||
      !b2b_causal_checked_product(batch_dim, 3, &three_batch_dim) ||
      !b2b_causal_checked_product(three_batch_dim, (uint64_t)seq_len,
                                  &input_count) ||
      !b2b_causal_checked_product((uint64_t)dim, 3, &three_dim) ||
      !b2b_causal_checked_product(three_dim, (uint64_t)kernel_size_proj,
                                  &proj_weight_count) ||
      !b2b_causal_checked_product((uint64_t)dim,
                                  (uint64_t)kernel_size_mixer,
                                  &mixer_weight_count)) {
    status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    goto done;
  }
  const size_t input_bytes = (size_t)input_count * sizeof(float);
  const size_t output_bytes = (size_t)output_count * sizeof(float);
  const size_t proj_weight_bytes =
      (size_t)proj_weight_count * sizeof(float);
  const size_t mixer_weight_bytes =
      (size_t)mixer_weight_count * sizeof(float);
  const size_t skip_bias_bytes = (size_t)dim * sizeof(float);

  status = b2b_causal_validate_pointer(x, input_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = b2b_causal_validate_pointer(weights_proj, proj_weight_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = b2b_causal_validate_pointer(weights_mixer, mixer_weight_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = b2b_causal_validate_pointer(skip_bias, skip_bias_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = b2b_causal_validate_pointer(y, output_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = b2b_causal_validate_pointer(y_gated, output_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  if (b2b_causal_ranges_overlap(y, output_bytes, y_gated, output_bytes) ||
      b2b_causal_ranges_overlap(y, output_bytes, x, input_bytes) ||
      b2b_causal_ranges_overlap(y, output_bytes, weights_proj,
                                proj_weight_bytes) ||
      b2b_causal_ranges_overlap(y, output_bytes, weights_mixer,
                                mixer_weight_bytes) ||
      b2b_causal_ranges_overlap(y, output_bytes, skip_bias,
                                skip_bias_bytes) ||
      b2b_causal_ranges_overlap(y_gated, output_bytes, x, input_bytes) ||
      b2b_causal_ranges_overlap(y_gated, output_bytes, weights_proj,
                                proj_weight_bytes) ||
      b2b_causal_ranges_overlap(y_gated, output_bytes, weights_mixer,
                                mixer_weight_bytes) ||
      b2b_causal_ranges_overlap(y_gated, output_bytes, skip_bias,
                                skip_bias_bytes)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }

  struct b2b_causal_module_cache *cache = NULL;
  status = b2b_causal_get_module(&cache);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  nvk_cudnn_b2b_causal_conv1d_params params = {0};
  params.x = (uint64_t)(uintptr_t)x;
  params.weights_proj = (uint64_t)(uintptr_t)weights_proj;
  params.weights_mixer = (uint64_t)(uintptr_t)weights_mixer;
  params.skip_bias = (uint64_t)(uintptr_t)skip_bias;
  params.y = (uint64_t)(uintptr_t)y;
  params.y_gated = (uint64_t)(uintptr_t)y_gated;
  params.batch = (uint32_t)batch;
  params.dim = (uint32_t)dim;
  params.seq_len = (uint32_t)seq_len;
  params.kernel_size_proj = (uint32_t)kernel_size_proj;
  params.kernel_size_mixer = (uint32_t)kernel_size_mixer;

  uint64_t blocks =
      (output_count + NVK_CUDNN_B2B_CAUSAL_CONV1D_BLOCK_SIZE - 1u) /
      NVK_CUDNN_B2B_CAUSAL_CONV1D_BLOCK_SIZE;
  if (blocks > cache->max_grid_x)
    blocks = cache->max_grid_x;
  if (blocks == 0) {
    status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    goto done;
  }
  void *arguments[] = {(void *)&params};
  status = b2b_causal_map_driver_error(cuLaunchKernel(
      cache->forward, (unsigned int)blocks, 1, 1,
      NVK_CUDNN_B2B_CAUSAL_CONV1D_BLOCK_SIZE, 1, 1, 0, (CUstream)stream,
      arguments, NULL));

done:
  nvk_cudnn_error_record(status, "cudnnB2BCausalConv1dForward", NULL);
  return status;
}
