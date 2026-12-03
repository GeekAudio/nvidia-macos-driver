#define _DARWIN_C_SOURCE 1
#include "cuda_subset.h"
#include "cudnn_api_lock.h"
#include "cudnn_error_internal.h"
#include "cudnn_pooling_internal.h"
#include "include/cudnn_subquadratic_ops.h"
#include "kernels/cudnn/causal_conv1d_f32_abi.h"

#include <dlfcn.h>
#include <limits.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define NVK_CUDNN_CAUSAL_KERNEL_ENV "NVK_CUDNN_CAUSAL_CONV1D_CUBIN"
#define NVK_CUDNN_CAUSAL_MAX_ELEMENTS UINT64_C(0x80000000)
#define NVK_CUDNN_CAUSAL_VERSION ((size_t)92801)

struct causal_module_cache {
  CUcontext context;
  unsigned long long context_id;
  CUmodule module;
  CUfunction forward;
  CUfunction backward_dx;
  CUfunction backward_dweight;
  CUfunction backward_dbias;
  uint32_t max_grid_x;
  uint32_t max_threads_per_block;
  struct causal_module_cache *next;
};

static struct causal_module_cache *g_causal_modules;
static pthread_mutex_t g_causal_modules_lock = PTHREAD_MUTEX_INITIALIZER;

static cudnnStatus_t causal_map_driver_error(CUresult result) {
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

static cudnnStatus_t causal_check_version(void) {
  return cudnnGetVersion() == NVK_CUDNN_CAUSAL_VERSION
             ? CUDNN_STATUS_SUCCESS
             : CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH;
}

static bool causal_kernel_size_supported(int kernel_size) {
  return (kernel_size >= 2 && kernel_size <= 8) || kernel_size == 16 ||
         kernel_size == 32 || kernel_size == 64 || kernel_size == 128 ||
         kernel_size == 256;
}

static bool causal_checked_product(uint64_t a, uint64_t b, uint64_t *out) {
  if (!out || a == 0 || b == 0 || a > UINT64_MAX / b)
    return false;
  *out = a * b;
  return *out <= NVK_CUDNN_CAUSAL_MAX_ELEMENTS &&
         *out <= SIZE_MAX / sizeof(float);
}

static bool causal_find_kernel_path(char *path, size_t capacity) {
  const char *override = getenv(NVK_CUDNN_CAUSAL_KERNEL_ENV);
  if (override && *override) {
    const int length = snprintf(path, capacity, "%s", override);
    return length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0;
  }

  Dl_info info;
  char library_path[PATH_MAX];
  if (dladdr((const void *)(uintptr_t)cudnnCausalConv1dForward, &info) == 0 ||
      !info.dli_fname || strlen(info.dli_fname) >= sizeof(library_path))
    return false;
  memcpy(library_path, info.dli_fname, strlen(info.dli_fname) + 1u);
  char *slash = strrchr(library_path, '/');
  if (!slash)
    return false;
  *slash = '\0';

  static const char *const candidates[] = {
      "../kernels/cudnn/causal_conv1d_f32.sm_86.cubin",
      "../../kernels/cudnn/causal_conv1d_f32.sm_86.cubin",
      "../cuda/kernels/cudnn/causal_conv1d_f32.sm_86.cubin",
      "kernels/cudnn/causal_conv1d_f32.sm_86.cubin",
      "../share/nvk-cuda/kernels/cudnn/causal_conv1d_f32.sm_86.cubin"};
  for (size_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); ++i) {
    const int length =
        snprintf(path, capacity, "%s/%s", library_path, candidates[i]);
    if (length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0)
      return true;
  }
  return false;
}

static void causal_discard_destroyed_contexts(void) {
  struct causal_module_cache **link = &g_causal_modules;
  while (*link) {
    struct causal_module_cache *entry = *link;
    unsigned long long live_id = 0;
    const CUresult result = cuCtxGetId(entry->context, &live_id);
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

static cudnnStatus_t causal_validate_kernel_abi(CUfunction function) {
  uint32_t parameter_count = 0;
  size_t parameter_offset = 0, parameter_size = 0;
  CUresult result =
      nvkCuFunctionGetParameterCount(function, &parameter_count);
  if (result == CUDA_SUCCESS && parameter_count == 1)
    result = cuFuncGetParamInfo(function, 0, &parameter_offset,
                                &parameter_size);
  if (result != CUDA_SUCCESS)
    return causal_map_driver_error(result);
  if (parameter_count != 1 || parameter_offset != 0 ||
      parameter_size != sizeof(nvk_cudnn_causal_conv1d_params))
    return CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t causal_get_module(struct causal_module_cache **cache_out) {
  if (!cache_out)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  *cache_out = NULL;

  CUcontext context = NULL;
  CUresult result = cuCtxGetCurrent(&context);
  if (result != CUDA_SUCCESS)
    return causal_map_driver_error(result);
  if (!context)
    return CUDNN_STATUS_NOT_INITIALIZED;
  unsigned long long context_id = 0;
  result = cuCtxGetId(context, &context_id);
  if (result != CUDA_SUCCESS)
    return causal_map_driver_error(result);

  pthread_mutex_lock(&g_causal_modules_lock);
  causal_discard_destroyed_contexts();
  for (struct causal_module_cache *entry = g_causal_modules; entry;
       entry = entry->next) {
    if (entry->context == context && entry->context_id == context_id) {
      *cache_out = entry;
      pthread_mutex_unlock(&g_causal_modules_lock);
      return CUDNN_STATUS_SUCCESS;
    }
  }

  CUdevice device = 0;
  result = cuCtxGetDevice(&device);
  int max_grid_x = 0, max_threads_per_block = 0;
  if (result == CUDA_SUCCESS)
    result = cuDeviceGetAttribute(&max_grid_x,
                                 CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, device);
  if (result == CUDA_SUCCESS)
    result = cuDeviceGetAttribute(&max_threads_per_block,
                                 CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                                 device);
  if (result != CUDA_SUCCESS) {
    pthread_mutex_unlock(&g_causal_modules_lock);
    return causal_map_driver_error(result);
  }
  if (max_grid_x <= 0 ||
      max_threads_per_block <
          (int)NVK_CUDNN_CAUSAL_CONV1D_BLOCK_SIZE) {
    pthread_mutex_unlock(&g_causal_modules_lock);
    return CUDNN_STATUS_NOT_SUPPORTED;
  }

  char path[PATH_MAX];
  if (!causal_find_kernel_path(path, sizeof(path))) {
    pthread_mutex_unlock(&g_causal_modules_lock);
    return CUDNN_STATUS_NOT_SUPPORTED;
  }
  struct causal_module_cache *entry = calloc(1, sizeof(*entry));
  if (!entry) {
    pthread_mutex_unlock(&g_causal_modules_lock);
    return CUDNN_STATUS_INTERNAL_ERROR_HOST_ALLOCATION_FAILED;
  }
  result = cuModuleLoad(&entry->module, path);
  if (result != CUDA_SUCCESS)
    goto load_failed;

#define CAUSAL_GET_FUNCTION(field, name)                                      \
  do {                                                                        \
    result = cuModuleGetFunction(&entry->field, entry->module, name);          \
    if (result != CUDA_SUCCESS)                                               \
      goto load_failed_with_module;                                           \
    cudnnStatus_t abi_status = causal_validate_kernel_abi(entry->field);      \
    if (abi_status != CUDNN_STATUS_SUCCESS) {                                 \
      (void)cuModuleUnload(entry->module);                                    \
      free(entry);                                                            \
      pthread_mutex_unlock(&g_causal_modules_lock);                           \
      return abi_status;                                                      \
    }                                                                         \
  } while (0)
  CAUSAL_GET_FUNCTION(forward, "nvk_cudnn_causal_conv1d_forward_f32_v1");
  CAUSAL_GET_FUNCTION(backward_dx,
                      "nvk_cudnn_causal_conv1d_backward_dx_f32_v1");
  CAUSAL_GET_FUNCTION(backward_dweight,
                      "nvk_cudnn_causal_conv1d_backward_dweight_f32_v1");
  CAUSAL_GET_FUNCTION(backward_dbias,
                      "nvk_cudnn_causal_conv1d_backward_dbias_f32_v1");
#undef CAUSAL_GET_FUNCTION

  entry->context = context;
  entry->context_id = context_id;
  entry->max_grid_x = (uint32_t)max_grid_x;
  entry->max_threads_per_block = (uint32_t)max_threads_per_block;
  entry->next = g_causal_modules;
  g_causal_modules = entry;
  *cache_out = entry;
  pthread_mutex_unlock(&g_causal_modules_lock);
  return CUDNN_STATUS_SUCCESS;

load_failed_with_module:
  (void)cuModuleUnload(entry->module);
load_failed: {
  const cudnnStatus_t status = causal_map_driver_error(result);
  free(entry);
  pthread_mutex_unlock(&g_causal_modules_lock);
  return status;
}
}

static cudnnStatus_t causal_validate_pointer(const void *pointer,
                                            size_t bytes) {
  if (!pointer)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  if (((uintptr_t)pointer & (sizeof(float) - 1u)) != 0)
    return CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER;
  return nvk_cudnn_pooling_internal_validate_device_span(pointer, bytes);
}

static cudnnStatus_t causal_launch(struct causal_module_cache *cache,
                                   CUfunction function,
                                   const nvk_cudnn_causal_conv1d_params *params,
                                   uint64_t work_items, cudaStream_t stream) {
  if (!cache || !function || !params || work_items == 0)
    return CUDNN_STATUS_BAD_PARAM;
  const uint64_t block_size = NVK_CUDNN_CAUSAL_CONV1D_BLOCK_SIZE;
  uint64_t blocks = (work_items + block_size - 1u) / block_size;
  if (blocks > cache->max_grid_x)
    blocks = cache->max_grid_x;
  if (blocks == 0)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  void *arguments[] = {(void *)params};
  return causal_map_driver_error(cuLaunchKernel(
      function, (unsigned int)blocks, 1, 1, (unsigned int)block_size, 1, 1,
      0, (CUstream)stream, arguments, NULL));
}

static bool causal_ranges_overlap(const void *left, size_t left_size,
                                  const void *right, size_t right_size) {
  return nvk_cudnn_pooling_internal_ranges_overlap(left, left_size, right,
                                                   right_size);
}

static cudnnStatus_t causal_validate_forward_args(
    const void *x, const void *weight, const void *bias, void *y, int batch,
    int dim, int seq_len, int kernel_size, cudnnDataType_t data_type,
    cudnnCausalConv1dActivation_t activation, uint64_t *element_count,
    size_t *element_bytes, size_t *weight_bytes, size_t *bias_bytes) {
  if (!x || !weight || !bias || !y)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  if (data_type != CUDNN_DATA_FLOAT)
    return CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
  if (activation != CUDNN_CAUSAL_CONV1D_ACTIVATION_IDENTITY &&
      activation != CUDNN_CAUSAL_CONV1D_ACTIVATION_SILU)
    return CUDNN_STATUS_BAD_PARAM;
  if (!causal_kernel_size_supported(kernel_size))
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  if (batch <= 0 || dim <= 0 || seq_len <= 0)
    return CUDNN_STATUS_BAD_PARAM;

  uint64_t batch_dim = 0, weight_count = 0;
  if (!causal_checked_product((uint64_t)batch, (uint64_t)dim, &batch_dim) ||
      !causal_checked_product(batch_dim, (uint64_t)seq_len, element_count) ||
      !causal_checked_product((uint64_t)dim, (uint64_t)kernel_size,
                              &weight_count))
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  *element_bytes = (size_t)*element_count * sizeof(float);
  *weight_bytes = (size_t)weight_count * sizeof(float);
  *bias_bytes = (size_t)dim * sizeof(float);
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t causal_validate_allocation(const void *pointer,
                                                size_t bytes) {
  return causal_validate_pointer(pointer, bytes);
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSubquadraticOpsVersionCheck(void) {
  NVK_CUDNN_API_GUARD();
  const cudnnStatus_t status = causal_check_version();
  nvk_cudnn_error_record(status, "cudnnSubquadraticOpsVersionCheck", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnCausalConv1dForward(
    cudaStream_t stream, const void *x, const void *weight, const void *bias,
    void *y, int batch, int dim, int seq_len, int kernel_size,
    cudnnDataType_t data_type, cudnnCausalConv1dActivation_t activation) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = causal_check_version();
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  uint64_t elements = 0;
  size_t element_bytes = 0, weight_bytes = 0, bias_bytes = 0;
  status = causal_validate_forward_args(
      x, weight, bias, y, batch, dim, seq_len, kernel_size, data_type,
      activation, &elements, &element_bytes, &weight_bytes, &bias_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = causal_validate_allocation(x, element_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = causal_validate_allocation(weight, weight_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = causal_validate_allocation(bias, bias_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = causal_validate_allocation(y, element_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (causal_ranges_overlap(y, element_bytes, x, element_bytes) ||
      causal_ranges_overlap(y, element_bytes, weight, weight_bytes) ||
      causal_ranges_overlap(y, element_bytes, bias, bias_bytes)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }

  struct causal_module_cache *cache = NULL;
  status = causal_get_module(&cache);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  nvk_cudnn_causal_conv1d_params params = {0};
  params.x = (uint64_t)(uintptr_t)x;
  params.weight = (uint64_t)(uintptr_t)weight;
  params.bias = (uint64_t)(uintptr_t)bias;
  params.y = (uint64_t)(uintptr_t)y;
  params.batch = (uint32_t)batch;
  params.dim = (uint32_t)dim;
  params.seq_len = (uint32_t)seq_len;
  params.kernel_size = (uint32_t)kernel_size;
  params.activation = (uint32_t)activation;
  status = causal_launch(cache, cache->forward, &params, elements, stream);
done:
  nvk_cudnn_error_record(status, "cudnnCausalConv1dForward", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnCausalConv1dBackward(
    cudaStream_t stream, const void *x, const void *weight, const void *bias,
    const void *dy, void *dx, void *dweight, void *dbias, int batch, int dim,
    int seq_len, int kernel_size, cudnnDataType_t data_type,
    cudnnDataType_t dw_data_type,
    cudnnCausalConv1dActivation_t activation) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = causal_check_version();
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (!dy || !dx || !dweight || !dbias) {
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    goto done;
  }
  if (dw_data_type != CUDNN_DATA_FLOAT) {
    status = CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
    goto done;
  }

  uint64_t elements = 0;
  size_t element_bytes = 0, weight_bytes = 0, bias_bytes = 0;
  status = causal_validate_forward_args(
      x, weight, bias, (void *)dy, batch, dim, seq_len, kernel_size, data_type,
      activation, &elements, &element_bytes, &weight_bytes, &bias_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = causal_validate_allocation(x, element_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = causal_validate_allocation(weight, weight_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = causal_validate_allocation(bias, bias_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = causal_validate_allocation(dy, element_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = causal_validate_allocation(dx, element_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = causal_validate_allocation(dweight, weight_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = causal_validate_allocation(dbias, bias_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  if (causal_ranges_overlap(dx, element_bytes, x, element_bytes) ||
      causal_ranges_overlap(dx, element_bytes, weight, weight_bytes) ||
      causal_ranges_overlap(dx, element_bytes, bias, bias_bytes) ||
      causal_ranges_overlap(dx, element_bytes, dy, element_bytes) ||
      causal_ranges_overlap(dweight, weight_bytes, x, element_bytes) ||
      causal_ranges_overlap(dweight, weight_bytes, weight, weight_bytes) ||
      causal_ranges_overlap(dweight, weight_bytes, bias, bias_bytes) ||
      causal_ranges_overlap(dweight, weight_bytes, dy, element_bytes) ||
      causal_ranges_overlap(dbias, bias_bytes, x, element_bytes) ||
      causal_ranges_overlap(dbias, bias_bytes, weight, weight_bytes) ||
      causal_ranges_overlap(dbias, bias_bytes, bias, bias_bytes) ||
      causal_ranges_overlap(dbias, bias_bytes, dy, element_bytes) ||
      causal_ranges_overlap(dx, element_bytes, dweight, weight_bytes) ||
      causal_ranges_overlap(dx, element_bytes, dbias, bias_bytes) ||
      causal_ranges_overlap(dweight, weight_bytes, dbias, bias_bytes)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }

  struct causal_module_cache *cache = NULL;
  status = causal_get_module(&cache);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  nvk_cudnn_causal_conv1d_params params = {0};
  params.x = (uint64_t)(uintptr_t)x;
  params.weight = (uint64_t)(uintptr_t)weight;
  params.bias = (uint64_t)(uintptr_t)bias;
  params.dy = (uint64_t)(uintptr_t)dy;
  params.dx = (uint64_t)(uintptr_t)dx;
  params.dweight = (uint64_t)(uintptr_t)dweight;
  params.dbias = (uint64_t)(uintptr_t)dbias;
  params.batch = (uint32_t)batch;
  params.dim = (uint32_t)dim;
  params.seq_len = (uint32_t)seq_len;
  params.kernel_size = (uint32_t)kernel_size;
  params.activation = (uint32_t)activation;
  status = causal_launch(cache, cache->backward_dx, &params, elements, stream);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = causal_launch(cache, cache->backward_dweight, &params,
                         (uint64_t)(uint32_t)dim *
                             (uint32_t)kernel_size,
                         stream);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = causal_launch(cache, cache->backward_dbias, &params,
                         (uint64_t)(uint32_t)dim, stream);
done:
  nvk_cudnn_error_record(status, "cudnnCausalConv1dBackward", NULL);
  return status;
}

/* NWH has its own module cache and cubin so the validated NHW path stays fixed. */
#define NVK_CUDNN_CAUSAL_NWH_KERNEL_ENV \
  "NVK_CUDNN_CAUSAL_CONV1D_NWH_CUBIN"

struct causal_nwh_module_cache {
  CUcontext context;
  unsigned long long context_id;
  CUmodule module;
  CUfunction forward;
  CUfunction backward_dx;
  CUfunction backward_dweight;
  CUfunction backward_dbias;
  uint32_t max_grid_x;
  struct causal_nwh_module_cache *next;
};

static struct causal_nwh_module_cache *g_causal_nwh_modules;
static pthread_mutex_t g_causal_nwh_modules_lock = PTHREAD_MUTEX_INITIALIZER;

static bool causal_nwh_find_kernel_path(char *path, size_t capacity) {
  const char *override = getenv(NVK_CUDNN_CAUSAL_NWH_KERNEL_ENV);
  if (override && *override) {
    const int length = snprintf(path, capacity, "%s", override);
    return length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0;
  }

  Dl_info info;
  char library_path[PATH_MAX];
  if (dladdr((const void *)(uintptr_t)cudnnCausalConv1dNwhForward, &info) == 0 ||
      !info.dli_fname || strlen(info.dli_fname) >= sizeof(library_path))
    return false;
  memcpy(library_path, info.dli_fname, strlen(info.dli_fname) + 1u);
  char *slash = strrchr(library_path, '/');
  if (!slash)
    return false;
  *slash = '\0';

  static const char *const candidates[] = {
      "../kernels/cudnn/causal_conv1d_nwh_f32.sm_86.cubin",
      "../../kernels/cudnn/causal_conv1d_nwh_f32.sm_86.cubin",
      "../cuda/kernels/cudnn/causal_conv1d_nwh_f32.sm_86.cubin",
      "kernels/cudnn/causal_conv1d_nwh_f32.sm_86.cubin",
      "../share/nvk-cuda/kernels/cudnn/causal_conv1d_nwh_f32.sm_86.cubin"};
  for (size_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); ++i) {
    const int length =
        snprintf(path, capacity, "%s/%s", library_path, candidates[i]);
    if (length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0)
      return true;
  }
  return false;
}

static void causal_nwh_discard_destroyed_contexts(void) {
  struct causal_nwh_module_cache **link = &g_causal_nwh_modules;
  while (*link) {
    struct causal_nwh_module_cache *entry = *link;
    unsigned long long live_id = 0;
    const CUresult result = cuCtxGetId(entry->context, &live_id);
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

static cudnnStatus_t causal_nwh_get_module(
    struct causal_nwh_module_cache **cache_out) {
  if (!cache_out)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  *cache_out = NULL;

  CUcontext context = NULL;
  CUresult result = cuCtxGetCurrent(&context);
  if (result != CUDA_SUCCESS)
    return causal_map_driver_error(result);
  if (!context)
    return CUDNN_STATUS_NOT_INITIALIZED;
  unsigned long long context_id = 0;
  result = cuCtxGetId(context, &context_id);
  if (result != CUDA_SUCCESS)
    return causal_map_driver_error(result);

  pthread_mutex_lock(&g_causal_nwh_modules_lock);
  causal_nwh_discard_destroyed_contexts();
  for (struct causal_nwh_module_cache *entry = g_causal_nwh_modules; entry;
       entry = entry->next) {
    if (entry->context == context && entry->context_id == context_id) {
      *cache_out = entry;
      pthread_mutex_unlock(&g_causal_nwh_modules_lock);
      return CUDNN_STATUS_SUCCESS;
    }
  }

  CUdevice device = 0;
  result = cuCtxGetDevice(&device);
  int max_grid_x = 0, max_threads_per_block = 0;
  if (result == CUDA_SUCCESS)
    result = cuDeviceGetAttribute(&max_grid_x,
                                 CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, device);
  if (result == CUDA_SUCCESS)
    result = cuDeviceGetAttribute(&max_threads_per_block,
                                 CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                                 device);
  if (result != CUDA_SUCCESS) {
    pthread_mutex_unlock(&g_causal_nwh_modules_lock);
    return causal_map_driver_error(result);
  }
  if (max_grid_x <= 0 ||
      max_threads_per_block <
          (int)NVK_CUDNN_CAUSAL_CONV1D_BLOCK_SIZE) {
    pthread_mutex_unlock(&g_causal_nwh_modules_lock);
    return CUDNN_STATUS_NOT_SUPPORTED;
  }

  char path[PATH_MAX];
  if (!causal_nwh_find_kernel_path(path, sizeof(path))) {
    pthread_mutex_unlock(&g_causal_nwh_modules_lock);
    return CUDNN_STATUS_NOT_SUPPORTED;
  }
  struct causal_nwh_module_cache *entry = calloc(1, sizeof(*entry));
  if (!entry) {
    pthread_mutex_unlock(&g_causal_nwh_modules_lock);
    return CUDNN_STATUS_INTERNAL_ERROR_HOST_ALLOCATION_FAILED;
  }
  result = cuModuleLoad(&entry->module, path);
  if (result != CUDA_SUCCESS)
    goto nwh_load_failed;

#define CAUSAL_NWH_GET_FUNCTION(field, name)                                  \
  do {                                                                        \
    result = cuModuleGetFunction(&entry->field, entry->module, name);          \
    if (result != CUDA_SUCCESS)                                               \
      goto nwh_load_failed_with_module;                                       \
    cudnnStatus_t abi_status = causal_validate_kernel_abi(entry->field);      \
    if (abi_status != CUDNN_STATUS_SUCCESS) {                                 \
      (void)cuModuleUnload(entry->module);                                    \
      free(entry);                                                            \
      pthread_mutex_unlock(&g_causal_nwh_modules_lock);                       \
      return abi_status;                                                      \
    }                                                                         \
  } while (0)
  CAUSAL_NWH_GET_FUNCTION(forward,
                          "nvk_cudnn_causal_conv1d_nwh_forward_f32_v1");
  CAUSAL_NWH_GET_FUNCTION(
      backward_dx, "nvk_cudnn_causal_conv1d_nwh_backward_dx_f32_v1");
  CAUSAL_NWH_GET_FUNCTION(backward_dweight,
                          "nvk_cudnn_causal_conv1d_nwh_backward_dweight_f32_v1");
  CAUSAL_NWH_GET_FUNCTION(backward_dbias,
                          "nvk_cudnn_causal_conv1d_nwh_backward_dbias_f32_v1");
#undef CAUSAL_NWH_GET_FUNCTION

  entry->context = context;
  entry->context_id = context_id;
  entry->max_grid_x = (uint32_t)max_grid_x;
  entry->next = g_causal_nwh_modules;
  g_causal_nwh_modules = entry;
  *cache_out = entry;
  pthread_mutex_unlock(&g_causal_nwh_modules_lock);
  return CUDNN_STATUS_SUCCESS;

nwh_load_failed_with_module:
  (void)cuModuleUnload(entry->module);
nwh_load_failed: {
  const cudnnStatus_t status = causal_map_driver_error(result);
  free(entry);
  pthread_mutex_unlock(&g_causal_nwh_modules_lock);
  return status;
}
}

static cudnnStatus_t causal_nwh_launch(
    struct causal_nwh_module_cache *cache, CUfunction function,
    const nvk_cudnn_causal_conv1d_params *params, uint64_t work_items,
    cudaStream_t stream) {
  if (!cache || !function || !params || work_items == 0)
    return CUDNN_STATUS_BAD_PARAM;
  const uint64_t block_size = NVK_CUDNN_CAUSAL_CONV1D_BLOCK_SIZE;
  uint64_t blocks = (work_items + block_size - 1u) / block_size;
  if (blocks > cache->max_grid_x)
    blocks = cache->max_grid_x;
  if (blocks == 0)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  void *arguments[] = {(void *)params};
  return causal_map_driver_error(cuLaunchKernel(
      function, (unsigned int)blocks, 1, 1, (unsigned int)block_size, 1, 1,
      0, (CUstream)stream, arguments, NULL));
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnCausalConv1dNwhForward(
    cudaStream_t stream, const void *x, const void *weight, const void *bias,
    void *y, int batch, int dim, int seq_len, int kernel_size,
    cudnnDataType_t data_type, cudnnCausalConv1dActivation_t activation) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = causal_check_version();
  if (status != CUDNN_STATUS_SUCCESS)
    goto nwh_done;

  uint64_t elements = 0;
  size_t element_bytes = 0, weight_bytes = 0, bias_bytes = 0;
  status = causal_validate_forward_args(
      x, weight, bias, y, batch, dim, seq_len, kernel_size, data_type,
      activation, &elements, &element_bytes, &weight_bytes, &bias_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto nwh_done;
  status = causal_validate_allocation(x, element_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto nwh_done;
  status = causal_validate_allocation(weight, weight_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto nwh_done;
  status = causal_validate_allocation(bias, bias_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto nwh_done;
  status = causal_validate_allocation(y, element_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto nwh_done;
  if (causal_ranges_overlap(y, element_bytes, x, element_bytes) ||
      causal_ranges_overlap(y, element_bytes, weight, weight_bytes) ||
      causal_ranges_overlap(y, element_bytes, bias, bias_bytes)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto nwh_done;
  }

  struct causal_nwh_module_cache *cache = NULL;
  status = causal_nwh_get_module(&cache);
  if (status != CUDNN_STATUS_SUCCESS)
    goto nwh_done;
  nvk_cudnn_causal_conv1d_params params = {0};
  params.x = (uint64_t)(uintptr_t)x;
  params.weight = (uint64_t)(uintptr_t)weight;
  params.bias = (uint64_t)(uintptr_t)bias;
  params.y = (uint64_t)(uintptr_t)y;
  params.batch = (uint32_t)batch;
  params.dim = (uint32_t)dim;
  params.seq_len = (uint32_t)seq_len;
  params.kernel_size = (uint32_t)kernel_size;
  params.activation = (uint32_t)activation;
  status = causal_nwh_launch(cache, cache->forward, &params, elements, stream);
nwh_done:
  nvk_cudnn_error_record(status, "cudnnCausalConv1dNwhForward", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnCausalConv1dNwhBackward(
    cudaStream_t stream, const void *x, const void *weight, const void *bias,
    const void *dy, void *dx, void *dweight, void *dbias, int batch, int dim,
    int seq_len, int kernel_size, cudnnDataType_t data_type,
    cudnnDataType_t dw_data_type,
    cudnnCausalConv1dActivation_t activation) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = causal_check_version();
  if (status != CUDNN_STATUS_SUCCESS)
    goto nwh_backward_done;
  if (!dy || !dx || !dweight || !dbias) {
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    goto nwh_backward_done;
  }
  if (dw_data_type != CUDNN_DATA_FLOAT) {
    status = CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
    goto nwh_backward_done;
  }

  uint64_t elements = 0;
  size_t element_bytes = 0, weight_bytes = 0, bias_bytes = 0;
  status = causal_validate_forward_args(
      x, weight, bias, (void *)dy, batch, dim, seq_len, kernel_size, data_type,
      activation, &elements, &element_bytes, &weight_bytes, &bias_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto nwh_backward_done;
  status = causal_validate_allocation(x, element_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto nwh_backward_done;
  status = causal_validate_allocation(weight, weight_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto nwh_backward_done;
  status = causal_validate_allocation(bias, bias_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto nwh_backward_done;
  status = causal_validate_allocation(dy, element_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto nwh_backward_done;
  status = causal_validate_allocation(dx, element_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto nwh_backward_done;
  status = causal_validate_allocation(dweight, weight_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto nwh_backward_done;
  status = causal_validate_allocation(dbias, bias_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto nwh_backward_done;

  if (causal_ranges_overlap(dx, element_bytes, x, element_bytes) ||
      causal_ranges_overlap(dx, element_bytes, weight, weight_bytes) ||
      causal_ranges_overlap(dx, element_bytes, bias, bias_bytes) ||
      causal_ranges_overlap(dx, element_bytes, dy, element_bytes) ||
      causal_ranges_overlap(dweight, weight_bytes, x, element_bytes) ||
      causal_ranges_overlap(dweight, weight_bytes, weight, weight_bytes) ||
      causal_ranges_overlap(dweight, weight_bytes, bias, bias_bytes) ||
      causal_ranges_overlap(dweight, weight_bytes, dy, element_bytes) ||
      causal_ranges_overlap(dbias, bias_bytes, x, element_bytes) ||
      causal_ranges_overlap(dbias, bias_bytes, weight, weight_bytes) ||
      causal_ranges_overlap(dbias, bias_bytes, bias, bias_bytes) ||
      causal_ranges_overlap(dbias, bias_bytes, dy, element_bytes) ||
      causal_ranges_overlap(dx, element_bytes, dweight, weight_bytes) ||
      causal_ranges_overlap(dx, element_bytes, dbias, bias_bytes) ||
      causal_ranges_overlap(dweight, weight_bytes, dbias, bias_bytes)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto nwh_backward_done;
  }

  struct causal_nwh_module_cache *cache = NULL;
  status = causal_nwh_get_module(&cache);
  if (status != CUDNN_STATUS_SUCCESS)
    goto nwh_backward_done;
  nvk_cudnn_causal_conv1d_params params = {0};
  params.x = (uint64_t)(uintptr_t)x;
  params.weight = (uint64_t)(uintptr_t)weight;
  params.bias = (uint64_t)(uintptr_t)bias;
  params.dy = (uint64_t)(uintptr_t)dy;
  params.dx = (uint64_t)(uintptr_t)dx;
  params.dweight = (uint64_t)(uintptr_t)dweight;
  params.dbias = (uint64_t)(uintptr_t)dbias;
  params.batch = (uint32_t)batch;
  params.dim = (uint32_t)dim;
  params.seq_len = (uint32_t)seq_len;
  params.kernel_size = (uint32_t)kernel_size;
  params.activation = (uint32_t)activation;
  status = causal_nwh_launch(cache, cache->backward_dx, &params, elements,
                             stream);
  if (status != CUDNN_STATUS_SUCCESS)
    goto nwh_backward_done;
  status = causal_nwh_launch(cache, cache->backward_dweight, &params,
                             (uint64_t)(uint32_t)dim *
                                 (uint32_t)kernel_size,
                             stream);
  if (status != CUDNN_STATUS_SUCCESS)
    goto nwh_backward_done;
  status = causal_nwh_launch(cache, cache->backward_dbias, &params,
                             (uint64_t)(uint32_t)dim, stream);
nwh_backward_done:
  nvk_cudnn_error_record(status, "cudnnCausalConv1dNwhBackward", NULL);
  return status;
}
