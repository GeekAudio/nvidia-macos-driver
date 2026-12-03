#define _DARWIN_C_SOURCE 1
#include "cuda_subset.h"
#include "cudnn_api_lock.h"
#include "cudnn_error_internal.h"
#include "cudnn_pooling_internal.h"
#include "include/cudnn_fft_causal_conv1d.h"
#include "include/cufft.h"
#include "kernels/cudnn/fft_causal_conv1d_f32_abi.h"

#include <dlfcn.h>
#include <limits.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define NVK_CUDNN_FFT_CAUSAL_CUBIN_ENV "NVK_CUDNN_FFT_CAUSAL_CONV1D_CUBIN"
#define NVK_CUDNN_FFT_CAUSAL_MAX_ELEMENTS UINT64_C(0x80000000)
#define NVK_CUDNN_FFT_CAUSAL_VERSION ((size_t)92801)

struct fft_causal_module_cache {
  CUcontext context;
  unsigned long long context_id;
  CUmodule module;
  CUfunction prepare_filter;
  CUfunction prepare_tiles;
  CUfunction multiply;
  CUfunction combine;
  CUfunction prepare_filter_f64;
  CUfunction prepare_tiles_f64;
  CUfunction multiply_f64;
  CUfunction combine_f64;
  bool has_f64_kernels;
  uint32_t max_grid_x;
  struct fft_causal_module_cache *next;
};

/* cuFFT destroy currently frees plan roots/workspace through a synchronizing
 * path, and this cuDNN ABI has no plan-destroy point. Retain at most one
 * batch-1 pair per 2K FFT length and transform precision until its context is
 * destroyed. FP16/BF16 reuse the single-precision pair after conversion. */
struct fft_causal_plan_cache {
  CUcontext context;
  unsigned long long context_id;
  int fft_len;
  bool double_precision;
  cufftHandle input_plan;
  cufftHandle inverse_plan;
  struct fft_causal_plan_cache *next;
};

static struct fft_causal_module_cache *g_fft_causal_modules;
static struct fft_causal_plan_cache *g_fft_causal_plans;
static pthread_mutex_t g_fft_causal_modules_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_fft_causal_call_lock = PTHREAD_MUTEX_INITIALIZER;

static cudnnStatus_t fft_causal_map_driver_error(CUresult result) {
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

static cudnnStatus_t fft_causal_map_cufft_error(cufftResult result) {
  switch (result) {
  case CUFFT_SUCCESS:
    return CUDNN_STATUS_SUCCESS;
  case CUFFT_ALLOC_FAILED:
    return CUDNN_STATUS_INTERNAL_ERROR_DEVICE_ALLOCATION_FAILED;
  case CUFFT_INVALID_SIZE:
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  case CUFFT_NOT_SUPPORTED:
    return CUDNN_STATUS_NOT_SUPPORTED;
  case CUFFT_INVALID_PLAN:
  case CUFFT_INVALID_TYPE:
  case CUFFT_INVALID_VALUE:
  case CUFFT_INCOMPLETE_PARAMETER_LIST:
    return CUDNN_STATUS_BAD_PARAM;
  case CUFFT_NO_WORKSPACE:
    return CUDNN_STATUS_INTERNAL_ERROR_DEVICE_ALLOCATION_FAILED;
  default:
    return CUDNN_STATUS_EXECUTION_FAILED;
  }
}

static bool fft_causal_checked_product(uint64_t a, uint64_t b,
                                       uint64_t *product) {
  if (!product || a == 0 || b == 0 || a > UINT64_MAX / b)
    return false;
  *product = a * b;
  return *product <= NVK_CUDNN_FFT_CAUSAL_MAX_ELEMENTS &&
         *product <= SIZE_MAX / sizeof(float);
}

static bool fft_causal_find_kernel_path(char *path, size_t capacity) {
  const char *override = getenv(NVK_CUDNN_FFT_CAUSAL_CUBIN_ENV);
  if (override && *override) {
    const int length = snprintf(path, capacity, "%s", override);
    return length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0;
  }
  Dl_info info;
  char library_path[PATH_MAX];
  if (dladdr((const void *)(uintptr_t)cudnnFFTCausalConv1dForward, &info) == 0 ||
      !info.dli_fname || strlen(info.dli_fname) >= sizeof(library_path))
    return false;
  memcpy(library_path, info.dli_fname, strlen(info.dli_fname) + 1u);
  char *slash = strrchr(library_path, '/');
  if (!slash)
    return false;
  *slash = '\0';
  static const char *const candidates[] = {
      "../kernels/cudnn/fft_causal_conv1d_f32.sm_86.cubin",
      "../../kernels/cudnn/fft_causal_conv1d_f32.sm_86.cubin",
      "../cuda/kernels/cudnn/fft_causal_conv1d_f32.sm_86.cubin",
      "kernels/cudnn/fft_causal_conv1d_f32.sm_86.cubin",
      "../share/nvk-cuda/kernels/cudnn/fft_causal_conv1d_f32.sm_86.cubin"};
  for (size_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); ++i) {
    const int length =
        snprintf(path, capacity, "%s/%s", library_path, candidates[i]);
    if (length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0)
      return true;
  }
  return false;
}

static cudnnStatus_t fft_causal_validate_kernel_abi(CUfunction function) {
  uint32_t count = 0;
  size_t offset = 0, size = 0;
  CUresult result = nvkCuFunctionGetParameterCount(function, &count);
  if (result == CUDA_SUCCESS && count == 1)
    result = cuFuncGetParamInfo(function, 0, &offset, &size);
  if (result != CUDA_SUCCESS)
    return fft_causal_map_driver_error(result);
  if (count != 1 || offset != 0 ||
      size != sizeof(nvk_cudnn_fft_causal_conv1d_params))
    return CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t fft_causal_load_f64_kernels(
    struct fft_causal_module_cache *entry) {
  if (!entry || !entry->module)
    return CUDNN_STATUS_BAD_PARAM;
  if (entry->has_f64_kernels)
    return CUDNN_STATUS_SUCCESS;
#define FFT_CAUSAL_GET_F64(field, name)                                        \
  do {                                                                         \
    CUresult result = cuModuleGetFunction(&entry->field, entry->module, name);  \
    if (result == CUDA_ERROR_NOT_FOUND)                                        \
      return CUDNN_STATUS_NOT_SUPPORTED;                                       \
    if (result != CUDA_SUCCESS)                                                \
      return fft_causal_map_driver_error(result);                              \
    const cudnnStatus_t abi_status = fft_causal_validate_kernel_abi(           \
        entry->field);                                                         \
    if (abi_status != CUDNN_STATUS_SUCCESS)                                    \
      return abi_status;                                                       \
  } while (0)
  FFT_CAUSAL_GET_F64(prepare_filter_f64,
      "nvk_cudnn_fft_causal_conv1d_prepare_filter_f64_v1");
  FFT_CAUSAL_GET_F64(prepare_tiles_f64,
      "nvk_cudnn_fft_causal_conv1d_prepare_tiles_f64_v1");
  FFT_CAUSAL_GET_F64(multiply_f64,
      "nvk_cudnn_fft_causal_conv1d_multiply_f64_v1");
  FFT_CAUSAL_GET_F64(combine_f64,
      "nvk_cudnn_fft_causal_conv1d_combine_f64_v1");
#undef FFT_CAUSAL_GET_F64
  entry->has_f64_kernels = true;
  return CUDNN_STATUS_SUCCESS;
}

static void fft_causal_discard_destroyed_contexts(void) {
  struct fft_causal_module_cache **link = &g_fft_causal_modules;
  while (*link) {
    struct fft_causal_module_cache *entry = *link;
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

static cudnnStatus_t fft_causal_get_module(
    bool allow_load, bool require_f64,
    struct fft_causal_module_cache **cache_out) {
  if (!cache_out)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  *cache_out = NULL;
  CUcontext context = NULL;
  CUresult result = cuCtxGetCurrent(&context);
  if (result != CUDA_SUCCESS)
    return fft_causal_map_driver_error(result);
  if (!context)
    return CUDNN_STATUS_NOT_INITIALIZED;
  unsigned long long context_id = 0;
  result = cuCtxGetId(context, &context_id);
  if (result != CUDA_SUCCESS)
    return fft_causal_map_driver_error(result);

  pthread_mutex_lock(&g_fft_causal_modules_lock);
  fft_causal_discard_destroyed_contexts();
  for (struct fft_causal_module_cache *entry = g_fft_causal_modules; entry;
       entry = entry->next) {
    if (entry->context == context && entry->context_id == context_id) {
      if (require_f64 && !entry->has_f64_kernels) {
        if (!allow_load) {
          pthread_mutex_unlock(&g_fft_causal_modules_lock);
          return CUDNN_STATUS_NOT_SUPPORTED;
        }
        const cudnnStatus_t status = fft_causal_load_f64_kernels(entry);
        if (status != CUDNN_STATUS_SUCCESS) {
          pthread_mutex_unlock(&g_fft_causal_modules_lock);
          return status;
        }
      }
      *cache_out = entry;
      pthread_mutex_unlock(&g_fft_causal_modules_lock);
      return CUDNN_STATUS_SUCCESS;
    }
  }
  if (!allow_load) {
    pthread_mutex_unlock(&g_fft_causal_modules_lock);
    return CUDNN_STATUS_NOT_SUPPORTED;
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
    pthread_mutex_unlock(&g_fft_causal_modules_lock);
    return fft_causal_map_driver_error(result);
  }
  if (max_grid_x <= 0 ||
      max_threads < (int)NVK_CUDNN_FFT_CAUSAL_CONV1D_BLOCK_SIZE) {
    pthread_mutex_unlock(&g_fft_causal_modules_lock);
    return CUDNN_STATUS_NOT_SUPPORTED;
  }

  char path[PATH_MAX];
  if (!fft_causal_find_kernel_path(path, sizeof(path))) {
    pthread_mutex_unlock(&g_fft_causal_modules_lock);
    return CUDNN_STATUS_NOT_SUPPORTED;
  }
  struct fft_causal_module_cache *entry = calloc(1, sizeof(*entry));
  if (!entry) {
    pthread_mutex_unlock(&g_fft_causal_modules_lock);
    return CUDNN_STATUS_INTERNAL_ERROR_HOST_ALLOCATION_FAILED;
  }
  result = cuModuleLoad(&entry->module, path);
  if (result != CUDA_SUCCESS)
    goto load_failed;

#define FFT_CAUSAL_GET_FUNCTION(field, name)                                  \
  do {                                                                        \
    result = cuModuleGetFunction(&entry->field, entry->module, name);          \
    if (result != CUDA_SUCCESS)                                               \
      goto load_failed_with_module;                                           \
    const cudnnStatus_t abi_status = fft_causal_validate_kernel_abi(          \
        entry->field);                                                        \
    if (abi_status != CUDNN_STATUS_SUCCESS) {                                 \
      (void)cuModuleUnload(entry->module);                                    \
      free(entry);                                                            \
      pthread_mutex_unlock(&g_fft_causal_modules_lock);                       \
      return abi_status;                                                      \
    }                                                                         \
  } while (0)
  FFT_CAUSAL_GET_FUNCTION(prepare_filter,
                          "nvk_cudnn_fft_causal_conv1d_prepare_filter_f32_v1");
  FFT_CAUSAL_GET_FUNCTION(prepare_tiles,
                          "nvk_cudnn_fft_causal_conv1d_prepare_tiles_f32_v1");
  FFT_CAUSAL_GET_FUNCTION(multiply,
                          "nvk_cudnn_fft_causal_conv1d_multiply_f32_v1");
  FFT_CAUSAL_GET_FUNCTION(combine,
                          "nvk_cudnn_fft_causal_conv1d_combine_f32_v1");
#undef FFT_CAUSAL_GET_FUNCTION
  if (require_f64) {
    const cudnnStatus_t f64_status = fft_causal_load_f64_kernels(entry);
    if (f64_status != CUDNN_STATUS_SUCCESS) {
      (void)cuModuleUnload(entry->module);
      free(entry);
      pthread_mutex_unlock(&g_fft_causal_modules_lock);
      return f64_status;
    }
  }

  entry->context = context;
  entry->context_id = context_id;
  entry->max_grid_x = (uint32_t)max_grid_x;
  entry->next = g_fft_causal_modules;
  g_fft_causal_modules = entry;
  *cache_out = entry;
  pthread_mutex_unlock(&g_fft_causal_modules_lock);
  return CUDNN_STATUS_SUCCESS;

load_failed_with_module:
  (void)cuModuleUnload(entry->module);
load_failed: {
  const cudnnStatus_t status = fft_causal_map_driver_error(result);
  free(entry);
  pthread_mutex_unlock(&g_fft_causal_modules_lock);
  return status;
}
}

static cudnnStatus_t fft_causal_launch(
    struct fft_causal_module_cache *cache, CUfunction function,
    const nvk_cudnn_fft_causal_conv1d_params *params, uint64_t work_items,
    cudaStream_t stream) {
  if (!cache || !function || !params || work_items == 0)
    return CUDNN_STATUS_BAD_PARAM;
  const uint64_t block = NVK_CUDNN_FFT_CAUSAL_CONV1D_BLOCK_SIZE;
  uint64_t grid = (work_items + block - 1u) / block;
  if (grid > cache->max_grid_x)
    grid = cache->max_grid_x;
  if (grid == 0)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  void *arguments[] = {(void *)params};
  return fft_causal_map_driver_error(cuLaunchKernel(
      function, (unsigned int)grid, 1, 1, (unsigned int)block, 1, 1, 0,
      (CUstream)stream, arguments, NULL));
}

static cudnnStatus_t fft_causal_validate_pointer(const void *pointer,
                                                 size_t bytes) {
  if (!pointer)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  if (((uintptr_t)pointer & 15u) != 0)
    return CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER;
  return nvk_cudnn_pooling_internal_validate_device_span(pointer, bytes);
}

static bool fft_causal_ranges_overlap(const void *left, size_t left_bytes,
                                     const void *right, size_t right_bytes) {
  return nvk_cudnn_pooling_internal_ranges_overlap(left, left_bytes, right,
                                                   right_bytes);
}

static size_t fft_causal_storage_element_size(cudnnDataType_t type) {
  switch (type) {
  case CUDNN_DATA_FLOAT:
    return sizeof(float);
  case CUDNN_DATA_DOUBLE:
    return sizeof(double);
  case CUDNN_DATA_HALF:
  case CUDNN_DATA_BFLOAT16:
    return sizeof(uint16_t);
  default:
    return 0;
  }
}

static cudnnStatus_t fft_causal_validate_shape(
    int batch, int dim, int seq_len, int kernel_size, cudnnDataType_t type,
    uint64_t *element_count, uint64_t *filter_count,
    uint64_t *batch_tile_count) {
  if (type != CUDNN_DATA_FLOAT && type != CUDNN_DATA_DOUBLE &&
      type != CUDNN_DATA_HALF && type != CUDNN_DATA_BFLOAT16)
    return CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
  if (batch <= 0 || dim <= 0 || seq_len <= 0)
    return CUDNN_STATUS_BAD_PARAM;
  /* cuDNN's SM_86 medium FFT limits are K<=4096 for FP64 and K<=8192
   * for FP16/BF16. Keep this implementation's validated FP32 K=16384 case. */
  const int max_kernel_size =
      type == CUDNN_DATA_DOUBLE ? 4096
      : (type == CUDNN_DATA_HALF || type == CUDNN_DATA_BFLOAT16) ? 8192
                                                                   : 16384;
  if (kernel_size < 128 || kernel_size > max_kernel_size ||
      (kernel_size & (kernel_size - 1)) != 0 || seq_len < kernel_size ||
      seq_len % kernel_size != 0)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;

  uint64_t batch_dim = 0, tiles = (uint64_t)(uint32_t)seq_len /
                                    (uint64_t)(uint32_t)kernel_size;
  if (!fft_causal_checked_product((uint64_t)(uint32_t)batch,
                                  (uint64_t)(uint32_t)dim, &batch_dim) ||
      !fft_causal_checked_product(batch_dim, (uint64_t)(uint32_t)seq_len,
                                  element_count) ||
      !fft_causal_checked_product((uint64_t)(uint32_t)dim,
                                  (uint64_t)(uint32_t)kernel_size,
                                  filter_count) ||
      !fft_causal_checked_product((uint64_t)(uint32_t)batch, tiles,
                                  batch_tile_count) ||
      *batch_tile_count > INT_MAX)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  return CUDNN_STATUS_SUCCESS;
}

static void fft_causal_discard_destroyed_plan_contexts(void) {
  struct fft_causal_plan_cache **link = &g_fft_causal_plans;
  while (*link) {
    struct fft_causal_plan_cache *entry = *link;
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

static cudnnStatus_t fft_causal_get_plans(
    CUcontext context, unsigned long long context_id, int fft_len,
    bool double_precision, cudaStream_t stream, bool allow_create,
    struct fft_causal_plan_cache **cache_out) {
  if (!cache_out)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  *cache_out = NULL;
  fft_causal_discard_destroyed_plan_contexts();
  struct fft_causal_plan_cache *entry = NULL;
  for (struct fft_causal_plan_cache *candidate = g_fft_causal_plans;
       candidate; candidate = candidate->next) {
    if (candidate->context == context &&
        candidate->context_id == context_id &&
        candidate->fft_len == fft_len &&
        candidate->double_precision == double_precision) {
      entry = candidate;
      break;
    }
  }
  if (!entry) {
    if (!allow_create)
      return CUDNN_STATUS_NOT_SUPPORTED;
    entry = calloc(1, sizeof(*entry));
    if (!entry)
      return CUDNN_STATUS_INTERNAL_ERROR_HOST_ALLOCATION_FAILED;
    entry->context = context;
    entry->context_id = context_id;
    entry->fft_len = fft_len;
    entry->double_precision = double_precision;
    entry->next = g_fft_causal_plans;
    g_fft_causal_plans = entry;
  }

  if (!allow_create && (!entry->input_plan || !entry->inverse_plan))
    return CUDNN_STATUS_NOT_SUPPORTED;

  /* Each transform is submitted as batch 1, so plan/workspace size depends
   * only on K and precision. Eight power-of-two widths are cached per context
   * for single and double precision independently. */
  const cufftType forward_type = double_precision ? CUFFT_D2Z : CUFFT_R2C;
  const cufftType inverse_type = double_precision ? CUFFT_Z2D : CUFFT_C2R;
  cufftResult cufft_result = CUFFT_SUCCESS;
  if (!entry->input_plan)
    cufft_result = cufftPlan1d(&entry->input_plan, fft_len, forward_type, 1);
  if (cufft_result == CUFFT_SUCCESS && entry->input_plan)
    cufft_result = cufftSetStream(entry->input_plan, stream);
  if (cufft_result == CUFFT_SUCCESS && !entry->inverse_plan)
    cufft_result = cufftPlan1d(&entry->inverse_plan, fft_len, inverse_type, 1);
  if (cufft_result == CUFFT_SUCCESS && entry->inverse_plan)
    cufft_result = cufftSetStream(entry->inverse_plan, stream);
  if (cufft_result != CUFFT_SUCCESS)
    return fft_causal_map_cufft_error(cufft_result);

  /* The CUDA shim currently maps explicit streams to one ordered Vulkan queue;
   * the host call lock keeps each batch-1 plan's scratch reuse ordered. */
  if (entry->input_plan && entry->inverse_plan) {
    *cache_out = entry;
    return CUDNN_STATUS_SUCCESS;
  }
  return CUDNN_STATUS_EXECUTION_FAILED;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnFFTCausalConv1dForward(
    cudaStream_t stream, const void *x, const void *weight, void *y,
    int batch, int dim, int seq_len, int kernel_size,
    cudnnDataType_t data_type) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = CUDNN_STATUS_SUCCESS;
  struct fft_causal_plan_cache *plans = NULL;
  CUdeviceptr input_tiles = 0, input_spectrum = 0, convolution_tiles = 0;
  bool cufft_lock_held = false;
  cufftResult cufft_result = CUFFT_SUCCESS;

  if (cudnnGetVersion() != NVK_CUDNN_FFT_CAUSAL_VERSION) {
    status = CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH;
    goto done;
  }
  if (!x || !weight || !y) {
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    goto done;
  }

  const size_t storage_element_bytes =
      fft_causal_storage_element_size(data_type);
  const bool double_precision = data_type == CUDNN_DATA_DOUBLE;
  const size_t fft_real_bytes =
      double_precision ? sizeof(cufftDoubleReal) : sizeof(cufftReal);
  const size_t fft_complex_bytes =
      double_precision ? sizeof(cufftDoubleComplex) : sizeof(cufftComplex);
  uint64_t element_count = 0, filter_count = 0, batch_tile_count = 0;
  status = fft_causal_validate_shape(batch, dim, seq_len, kernel_size,
                                     data_type, &element_count, &filter_count,
                                     &batch_tile_count);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  const uint64_t transform_count = batch_tile_count + 1u;
  uint64_t input_tile_elements = 0, data_spectrum_elements = 0;
  uint64_t spectrum_elements = 0;
  if (transform_count > INT_MAX ||
      !fft_causal_checked_product(transform_count,
                                  (uint64_t)(uint32_t)kernel_size * 2u,
                                  &input_tile_elements) ||
      !fft_causal_checked_product(batch_tile_count,
                                  (uint64_t)(uint32_t)kernel_size + 1u,
                                  &data_spectrum_elements) ||
      !fft_causal_checked_product(transform_count,
                                  (uint64_t)(uint32_t)kernel_size + 1u,
                                  &spectrum_elements)) {
    status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    goto done;
  }
  if (storage_element_bytes == 0 ||
      element_count > SIZE_MAX / storage_element_bytes ||
      filter_count > SIZE_MAX / storage_element_bytes ||
      input_tile_elements > SIZE_MAX / fft_real_bytes ||
      spectrum_elements > SIZE_MAX / fft_complex_bytes) {
    status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    goto done;
  }

  const size_t element_bytes =
      (size_t)element_count * storage_element_bytes;
  const size_t filter_bytes =
      (size_t)filter_count * storage_element_bytes;
  const size_t input_tiles_bytes =
      (size_t)input_tile_elements * fft_real_bytes;
  const size_t input_spectrum_bytes =
      (size_t)spectrum_elements * fft_complex_bytes;
  const size_t convolution_tiles_bytes =
      (size_t)(input_tile_elements - (uint64_t)(uint32_t)kernel_size * 2u) *
      fft_real_bytes;

  status = fft_causal_validate_pointer(x, element_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = fft_causal_validate_pointer(weight, filter_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = fft_causal_validate_pointer(y, element_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (fft_causal_ranges_overlap(y, element_bytes, x, element_bytes) ||
      fft_causal_ranges_overlap(y, element_bytes, weight, filter_bytes)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }

  CUcontext context = NULL;
  CUresult driver_result = cuCtxGetCurrent(&context);
  if (driver_result != CUDA_SUCCESS) {
    status = fft_causal_map_driver_error(driver_result);
    goto done;
  }
  if (!context) {
    status = CUDNN_STATUS_NOT_INITIALIZED;
    goto done;
  }
  unsigned long long context_id = 0;
  driver_result = cuCtxGetId(context, &context_id);
  if (driver_result != CUDA_SUCCESS) {
    status = fft_causal_map_driver_error(driver_result);
    goto done;
  }
  CUdevice device = 0;
  int compute_major = 0, compute_minor = 0;
  driver_result = cuCtxGetDevice(&device);
  if (driver_result == CUDA_SUCCESS)
    driver_result = cuDeviceGetAttribute(
        &compute_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device);
  if (driver_result == CUDA_SUCCESS)
    driver_result = cuDeviceGetAttribute(
        &compute_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device);
  if (driver_result != CUDA_SUCCESS) {
    status = fft_causal_map_driver_error(driver_result);
    goto done;
  }
  if (compute_major != 8 || compute_minor != 6) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }
  /* Cache misses create cuFFT plans and upload roots through non-capturable
   * setup calls. A warmed module and plan pair can be retained by a graph. */
  CUstreamCaptureStatus capture_status = CU_STREAM_CAPTURE_STATUS_NONE;
  driver_result = cuStreamIsCapturing((CUstream)stream, &capture_status);
  if (driver_result != CUDA_SUCCESS) {
    status = fft_causal_map_driver_error(driver_result);
    goto done;
  }
  if (capture_status == CU_STREAM_CAPTURE_STATUS_INVALIDATED) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }
  const bool capturing = capture_status == CU_STREAM_CAPTURE_STATUS_ACTIVE;

  struct fft_causal_module_cache *module = NULL;
  status = fft_causal_get_module(!capturing, double_precision, &module);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  /* The medium algorithm uses overlap-add tiles of K input samples and a
   * 2K real FFT. The first K output samples are the block head; the following
   * K-1 samples overlap the next block. The standard cuFFT R2C layout stores
   * K+1 complex bins for a 2K transform. */
  const int fft_len = kernel_size * 2;
  pthread_mutex_lock(&g_fft_causal_call_lock);
  cufft_lock_held = true;
  status = fft_causal_get_plans(context, context_id, fft_len,
                                double_precision, stream, !capturing, &plans);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  driver_result = cuMemAllocAsync(&input_tiles, input_tiles_bytes,
                                  (CUstream)stream);
  if (driver_result == CUDA_SUCCESS)
    driver_result = cuMemAllocAsync(&input_spectrum, input_spectrum_bytes,
                                    (CUstream)stream);
  if (driver_result == CUDA_SUCCESS)
    driver_result = cuMemAllocAsync(&convolution_tiles,
                                    convolution_tiles_bytes,
                                    (CUstream)stream);
  if (driver_result != CUDA_SUCCESS) {
    status = fft_causal_map_driver_error(driver_result);
    goto done;
  }

  for (int channel = 0; channel < dim && status == CUDNN_STATUS_SUCCESS;
       ++channel) {
    nvk_cudnn_fft_causal_conv1d_params params = {0};
    params.x = (uint64_t)(uintptr_t)x;
    params.weight = (uint64_t)(uintptr_t)weight;
    params.y = (uint64_t)(uintptr_t)y;
    params.input_tiles = (uint64_t)input_tiles;
    params.input_spectrum = (uint64_t)input_spectrum;
    params.filter_padded = (uint64_t)(
        input_tiles + batch_tile_count * (uint64_t)fft_len * fft_real_bytes);
    params.filter_spectrum =
        (uint64_t)(input_spectrum +
                   batch_tile_count * ((uint64_t)kernel_size + 1u) *
                       fft_complex_bytes);
    params.convolution_tiles = (uint64_t)convolution_tiles;
    params.batch = (uint32_t)batch;
    params.dim = (uint32_t)dim;
    params.seq_len = (uint32_t)seq_len;
    params.kernel_size = (uint32_t)kernel_size;
    params.tile_count = (uint32_t)(seq_len / kernel_size);
    params.fft_len = (uint32_t)fft_len;
    params.channel = (uint32_t)channel;
    params.data_type = (uint32_t)data_type;

    CUfunction prepare_filter = double_precision
        ? module->prepare_filter_f64 : module->prepare_filter;
    CUfunction prepare_tiles = double_precision
        ? module->prepare_tiles_f64 : module->prepare_tiles;
    CUfunction multiply = double_precision
        ? module->multiply_f64 : module->multiply;
    CUfunction combine = double_precision
        ? module->combine_f64 : module->combine;
    status = fft_causal_launch(module, prepare_filter, &params,
                               (uint64_t)(uint32_t)fft_len, stream);
    if (status == CUDNN_STATUS_SUCCESS)
      status = fft_causal_launch(module, prepare_tiles, &params,
                                 (uint64_t)batch_tile_count *
                                     (uint64_t)(uint32_t)fft_len,
                                 stream);
    const uint64_t tile_input_stride_bytes =
        (uint64_t)(uint32_t)fft_len * fft_real_bytes;
    const uint64_t tile_spectrum_stride_bytes =
        ((uint64_t)(uint32_t)kernel_size + 1u) * fft_complex_bytes;
    for (uint64_t tile = 0;
         tile < batch_tile_count && status == CUDNN_STATUS_SUCCESS; ++tile) {
      const CUdeviceptr tile_input =
          input_tiles + tile * tile_input_stride_bytes;
      const CUdeviceptr tile_spectrum =
          input_spectrum + tile * tile_spectrum_stride_bytes;
      cufft_result = double_precision
          ? cufftExecD2Z(plans->input_plan,
                         (cufftDoubleReal *)(uintptr_t)tile_input,
                         (cufftDoubleComplex *)(uintptr_t)tile_spectrum)
          : cufftExecR2C(plans->input_plan,
                         (cufftReal *)(uintptr_t)tile_input,
                         (cufftComplex *)(uintptr_t)tile_spectrum);
      if (cufft_result != CUFFT_SUCCESS)
        status = fft_causal_map_cufft_error(cufft_result);
    }
    if (status == CUDNN_STATUS_SUCCESS) {
      const CUdeviceptr filter_input =
          input_tiles + batch_tile_count * tile_input_stride_bytes;
      const CUdeviceptr filter_spectrum =
          input_spectrum + batch_tile_count * tile_spectrum_stride_bytes;
      cufft_result = double_precision
          ? cufftExecD2Z(plans->input_plan,
                         (cufftDoubleReal *)(uintptr_t)filter_input,
                         (cufftDoubleComplex *)(uintptr_t)filter_spectrum)
          : cufftExecR2C(plans->input_plan,
                         (cufftReal *)(uintptr_t)filter_input,
                         (cufftComplex *)(uintptr_t)filter_spectrum);
      if (cufft_result != CUFFT_SUCCESS)
        status = fft_causal_map_cufft_error(cufft_result);
    }

    if (status == CUDNN_STATUS_SUCCESS)
      status = fft_causal_launch(module, multiply, &params,
                                 data_spectrum_elements, stream);
    for (uint64_t tile = 0;
         tile < batch_tile_count && status == CUDNN_STATUS_SUCCESS; ++tile) {
      const CUdeviceptr tile_spectrum =
          input_spectrum + tile * tile_spectrum_stride_bytes;
      const CUdeviceptr tile_convolution =
          convolution_tiles + tile * tile_input_stride_bytes;
      cufft_result = double_precision
          ? cufftExecZ2D(plans->inverse_plan,
                         (cufftDoubleComplex *)(uintptr_t)tile_spectrum,
                         (cufftDoubleReal *)(uintptr_t)tile_convolution)
          : cufftExecC2R(plans->inverse_plan,
                         (cufftComplex *)(uintptr_t)tile_spectrum,
                         (cufftReal *)(uintptr_t)tile_convolution);
      if (cufft_result != CUFFT_SUCCESS)
        status = fft_causal_map_cufft_error(cufft_result);
    }

    if (status == CUDNN_STATUS_SUCCESS)
      status = fft_causal_launch(module, combine, &params,
                                 (uint64_t)(uint32_t)batch *
                                     (uint64_t)(uint32_t)seq_len,
                                 stream);
  }

done:
  if (convolution_tiles) {
    driver_result = cuMemFreeAsync(convolution_tiles, (CUstream)stream);
    if (status == CUDNN_STATUS_SUCCESS && driver_result != CUDA_SUCCESS)
      status = fft_causal_map_driver_error(driver_result);
  }
  if (input_spectrum) {
    driver_result = cuMemFreeAsync(input_spectrum, (CUstream)stream);
    if (status == CUDNN_STATUS_SUCCESS && driver_result != CUDA_SUCCESS)
      status = fft_causal_map_driver_error(driver_result);
  }
  if (input_tiles) {
    driver_result = cuMemFreeAsync(input_tiles, (CUstream)stream);
    if (status == CUDNN_STATUS_SUCCESS && driver_result != CUDA_SUCCESS)
      status = fft_causal_map_driver_error(driver_result);
  }
  if (cufft_lock_held)
    pthread_mutex_unlock(&g_fft_causal_call_lock);
  nvk_cudnn_error_record(status, "cudnnFFTCausalConv1dForward", NULL);
  return status;
}
