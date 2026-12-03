#define _DARWIN_C_SOURCE 1
#include "cuda_subset.h"
#include "cudnn_api_lock.h"
#include "cudnn_error_internal.h"
#include "cudnn_pooling_internal.h"
#include "include/cudnn_longfft_causal_conv1d.h"
#include "include/cufft.h"
#include "kernels/cudnn/longfft_causal_conv1d_f32_abi.h"

#include <dlfcn.h>
#include <limits.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define NVK_CUDNN_LONGFFT_CAUSAL_CUBIN_ENV \
  "NVK_CUDNN_LONGFFT_CAUSAL_CONV1D_CUBIN"
#define NVK_CUDNN_LONGFFT_CAUSAL_MAX_ELEMENTS UINT64_C(0x80000000)
#define NVK_CUDNN_LONGFFT_CAUSAL_VERSION ((size_t)92801)
#define NVK_CUDNN_LONG_FFT_MIN_LENGTH UINT32_C(4096)
#define NVK_CUDNN_LONG_FFT_MAX_LENGTH UINT32_C(8388608)

struct fft_causal_module_cache {
  CUcontext context;
  unsigned long long context_id;
  CUmodule module;
  CUfunction prepare_filter;
  CUfunction prepare_tiles;
  CUfunction multiply;
  CUfunction combine;
  CUfunction reduce_dweight;
  uint32_t max_grid_x;
  struct fft_causal_module_cache *next;
};

/* cuFFT destroy currently frees plan roots/workspace through a synchronizing
 * path, and this cuDNN ABI has no plan-destroy point. Retain at most one
 * batch-1 pair per 2K FFT length until its owning context is destroyed. */
struct fft_causal_plan_cache {
  CUcontext context;
  unsigned long long context_id;
  int fft_len;
  bool external_workspace;
  size_t work_area_bytes;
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
  return *product <= NVK_CUDNN_LONGFFT_CAUSAL_MAX_ELEMENTS &&
         *product <= SIZE_MAX / sizeof(float);
}

static bool fft_causal_size_product(size_t a, size_t b, size_t *product) {
  if (!product || (b != 0 && a > SIZE_MAX / b))
    return false;
  *product = a * b;
  return true;
}

static bool fft_causal_size_add(size_t a, size_t b, size_t *sum) {
  if (!sum || a > SIZE_MAX - b)
    return false;
  *sum = a + b;
  return true;
}

static bool fft_causal_align16(size_t value, size_t *aligned) {
  if (!aligned || value > SIZE_MAX - 15u)
    return false;
  *aligned = (value + 15u) & ~(size_t)15u;
  return true;
}

static bool fft_causal_find_kernel_path(char *path, size_t capacity) {
  const char *override = getenv(NVK_CUDNN_LONGFFT_CAUSAL_CUBIN_ENV);
  if (override && *override) {
    const int length = snprintf(path, capacity, "%s", override);
    return length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0;
  }
  Dl_info info;
  char library_path[PATH_MAX];
  if (dladdr((const void *)(uintptr_t)cudnnLongFFTCausalConv1dForward, &info) == 0 ||
      !info.dli_fname || strlen(info.dli_fname) >= sizeof(library_path))
    return false;
  memcpy(library_path, info.dli_fname, strlen(info.dli_fname) + 1u);
  char *slash = strrchr(library_path, '/');
  if (!slash)
    return false;
  *slash = '\0';
  static const char *const candidates[] = {
      "../kernels/cudnn/longfft_causal_conv1d_f32.sm_86.cubin",
      "../../kernels/cudnn/longfft_causal_conv1d_f32.sm_86.cubin",
      "../cuda/kernels/cudnn/longfft_causal_conv1d_f32.sm_86.cubin",
      "kernels/cudnn/longfft_causal_conv1d_f32.sm_86.cubin",
      "../share/nvk-cuda/kernels/cudnn/longfft_causal_conv1d_f32.sm_86.cubin"};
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
      size != sizeof(nvk_cudnn_longfft_causal_conv1d_params))
    return CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH;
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
    bool allow_load, struct fft_causal_module_cache **cache_out) {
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
      max_threads < (int)NVK_CUDNN_LONGFFT_CAUSAL_CONV1D_BLOCK_SIZE) {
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
                          "nvk_cudnn_longfft_causal_conv1d_prepare_filter_f32_v1");
  FFT_CAUSAL_GET_FUNCTION(prepare_tiles,
                          "nvk_cudnn_longfft_causal_conv1d_prepare_tiles_f32_v1");
  FFT_CAUSAL_GET_FUNCTION(multiply,
                          "nvk_cudnn_longfft_causal_conv1d_multiply_f32_v1");
  FFT_CAUSAL_GET_FUNCTION(combine,
                          "nvk_cudnn_longfft_causal_conv1d_combine_f32_v1");
  FFT_CAUSAL_GET_FUNCTION(
      reduce_dweight,
      "nvk_cudnn_longfft_causal_conv1d_reduce_dweight_f32_v1");
#undef FFT_CAUSAL_GET_FUNCTION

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
    const nvk_cudnn_longfft_causal_conv1d_params *params, uint64_t work_items,
    cudaStream_t stream) {
  if (!cache || !function || !params || work_items == 0)
    return CUDNN_STATUS_BAD_PARAM;
  const uint64_t block = NVK_CUDNN_LONGFFT_CAUSAL_CONV1D_BLOCK_SIZE;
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

static cufftResult fft_causal_create_long_plan(cufftHandle *plan_out,
                                               int fft_len, cufftType type,
                                               cudaStream_t stream,
                                               size_t *work_area_bytes) {
  if (!plan_out || !work_area_bytes)
    return CUFFT_INVALID_VALUE;
  *plan_out = 0;
  *work_area_bytes = 0;
  cufftResult result = cufftCreate(plan_out);
  if (result != CUFFT_SUCCESS)
    return result;
  result = cufftSetAutoAllocation(*plan_out, 0);
  int dimensions[1] = {fft_len};
  if (result == CUFFT_SUCCESS)
    result = cufftMakePlanMany(*plan_out, 1, dimensions, NULL, 1, 1, NULL, 1,
                               1, type, 1, work_area_bytes);
  if (result == CUFFT_SUCCESS)
    result = cufftSetStream(*plan_out, stream);
  if (result != CUFFT_SUCCESS) {
    (void)cufftDestroy(*plan_out);
    *plan_out = 0;
  }
  return result;
}

static cudnnStatus_t fft_causal_get_plans(
    CUcontext context, unsigned long long context_id, int fft_len,
    cudaStream_t stream, bool external_workspace, bool allow_create,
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
        candidate->external_workspace == external_workspace) {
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
    entry->external_workspace = external_workspace;
    entry->next = g_fft_causal_plans;
    g_fft_causal_plans = entry;
  }

  if (!allow_create && (!entry->input_plan || !entry->inverse_plan))
    return CUDNN_STATUS_NOT_SUPPORTED;

  /* The long API binds both batch-1
   * plans to the caller's reported workspace so transient bytes are visible. */
  cufftResult cufft_result = CUFFT_SUCCESS;
  size_t input_work_area_bytes = 0, inverse_work_area_bytes = 0;
  if (!entry->input_plan) {
    if (external_workspace)
      cufft_result = fft_causal_create_long_plan(
          &entry->input_plan, fft_len, CUFFT_R2C, stream,
          &input_work_area_bytes);
    else
      cufft_result = cufftPlan1d(&entry->input_plan, fft_len, CUFFT_R2C, 1);
  }
  if (cufft_result == CUFFT_SUCCESS && entry->input_plan)
    cufft_result = cufftSetStream(entry->input_plan, stream);
  if (cufft_result == CUFFT_SUCCESS && !entry->inverse_plan) {
    if (external_workspace)
      cufft_result = fft_causal_create_long_plan(
          &entry->inverse_plan, fft_len, CUFFT_C2R, stream,
          &inverse_work_area_bytes);
    else
      cufft_result = cufftPlan1d(&entry->inverse_plan, fft_len, CUFFT_C2R, 1);
  }
  if (cufft_result == CUFFT_SUCCESS && entry->inverse_plan)
    cufft_result = cufftSetStream(entry->inverse_plan, stream);
  if (cufft_result != CUFFT_SUCCESS)
    return fft_causal_map_cufft_error(cufft_result);

  if (external_workspace) {
    size_t actual_work_area_bytes = 0;
    cufft_result = cufftGetSize(entry->input_plan, &input_work_area_bytes);
    if (cufft_result == CUFFT_SUCCESS)
      cufft_result = cufftGetSize(entry->inverse_plan,
                                  &inverse_work_area_bytes);
    if (cufft_result != CUFFT_SUCCESS)
      return fft_causal_map_cufft_error(cufft_result);
    actual_work_area_bytes = input_work_area_bytes > inverse_work_area_bytes
                                 ? input_work_area_bytes
                                 : inverse_work_area_bytes;
    if (entry->work_area_bytes != 0 &&
        entry->work_area_bytes != actual_work_area_bytes)
      return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    entry->work_area_bytes = actual_work_area_bytes;
  }

  /* The CUDA shim currently maps explicit streams to one ordered Vulkan queue;
   * the host call lock keeps each batch-1 plan's scratch reuse ordered. */
  if (entry->input_plan && entry->inverse_plan) {
    *cache_out = entry;
    return CUDNN_STATUS_SUCCESS;
  }
  return CUDNN_STATUS_EXECUTION_FAILED;
}

struct fft_causal_long_layout {
  int fft_len;
  uint32_t spectrum_stride_bins;
  size_t filter_padded_offset;
  size_t dy_spectrum_offset;
  size_t product_spectrum_offset;
  size_t convolution_tiles_offset;
  size_t plan_work_area_offset;
  size_t workspace_bytes;
  size_t reserve_filter_offset;
  size_t reserve_channel_stride;
  size_t reserve_bytes;
};

static cudnnStatus_t fft_causal_long_make_layout(
    int batch, int dim, int seq_len, int kernel_size, cudnnDataType_t type,
    struct fft_causal_long_layout *layout) {
  if (!layout)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  memset(layout, 0, sizeof(*layout));
  if (type != CUDNN_DATA_FLOAT)
    return CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
  if (batch <= 0 || dim <= 0 || seq_len <= 0 || kernel_size <= 0)
    return CUDNN_STATUS_BAD_PARAM;
  if (seq_len != kernel_size ||
      (uint32_t)kernel_size < NVK_CUDNN_LONG_FFT_MIN_LENGTH ||
      (uint32_t)kernel_size > NVK_CUDNN_LONG_FFT_MAX_LENGTH ||
      ((uint32_t)kernel_size & ((uint32_t)kernel_size - 1u)) != 0)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;

  uint64_t batch_dim = 0, element_count = 0, filter_count = 0;
  uint64_t batch_fft_elements = 0;
  if (!fft_causal_checked_product((uint64_t)(uint32_t)batch,
                                  (uint64_t)(uint32_t)dim, &batch_dim) ||
      !fft_causal_checked_product(batch_dim, (uint64_t)(uint32_t)seq_len,
                                  &element_count) ||
      !fft_causal_checked_product((uint64_t)(uint32_t)dim,
                                  (uint64_t)(uint32_t)kernel_size,
                                  &filter_count) ||
      !fft_causal_checked_product((uint64_t)(uint32_t)batch,
                                  (uint64_t)(uint32_t)kernel_size * 2u,
                                  &batch_fft_elements))
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  (void)element_count;
  (void)filter_count;
  if (batch_fft_elements > UINT32_MAX ||
      (uint64_t)(uint32_t)kernel_size * 2u > INT_MAX)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;

  const size_t fft_len = (size_t)(uint32_t)kernel_size * 2u;
  const size_t bins = (size_t)(uint32_t)kernel_size + 1u;
  size_t stride_bins = bins;
  if (stride_bins & 1u)
    ++stride_bins;
  if (stride_bins > UINT32_MAX)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  layout->fft_len = (int)fft_len;
  layout->spectrum_stride_bins = (uint32_t)stride_bins;

  size_t input_rows = 0, input_elements = 0, input_bytes = 0;
  size_t spectrum_elements = 0, spectrum_bytes = 0;
  size_t convolution_elements = 0, convolution_bytes = 0;
  size_t cufft_work_bytes = 0;
  if (!fft_causal_size_add((size_t)batch, 1u, &input_rows) ||
      !fft_causal_size_product(input_rows, fft_len, &input_elements) ||
      !fft_causal_size_product(input_elements, sizeof(float), &input_bytes) ||
      !fft_causal_size_product((size_t)batch, stride_bins,
                               &spectrum_elements) ||
      !fft_causal_size_product(spectrum_elements, sizeof(cufftComplex),
                               &spectrum_bytes) ||
      !fft_causal_size_product((size_t)batch, fft_len,
                               &convolution_elements) ||
      !fft_causal_size_product(convolution_elements, sizeof(float),
                               &convolution_bytes) ||
      !fft_causal_size_product(fft_len,
                               sizeof(cufftReal) +
                                   2u * sizeof(cufftComplex),
                               &cufft_work_bytes))
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;

  size_t offset = 0, end = 0;
  layout->filter_padded_offset = (size_t)batch * fft_len * sizeof(float);
  if (!fft_causal_align16(input_bytes, &offset) ||
      !fft_causal_size_add(offset, spectrum_bytes, &end) ||
      !fft_causal_align16(end, &layout->product_spectrum_offset) ||
      !fft_causal_size_add(layout->product_spectrum_offset, spectrum_bytes,
                           &end) ||
      !fft_causal_align16(end, &layout->convolution_tiles_offset) ||
      !fft_causal_size_add(layout->convolution_tiles_offset,
                           convolution_bytes, &end) ||
      !fft_causal_align16(end, &layout->plan_work_area_offset) ||
      !fft_causal_size_add(layout->plan_work_area_offset, cufft_work_bytes,
                           &layout->workspace_bytes))
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  layout->dy_spectrum_offset = offset;

  size_t spectrum_row_bytes = 0, signal_spectra_bytes = 0;
  size_t filter_spectrum_bytes = 0;
  if (!fft_causal_size_product(stride_bins, sizeof(cufftComplex),
                               &spectrum_row_bytes) ||
      !fft_causal_size_product((size_t)batch, spectrum_row_bytes,
                               &layout->reserve_filter_offset) ||
      !fft_causal_size_product(bins, sizeof(cufftComplex),
                               &filter_spectrum_bytes) ||
      !fft_causal_size_add(layout->reserve_filter_offset,
                           filter_spectrum_bytes, &signal_spectra_bytes) ||
      !fft_causal_align16(signal_spectra_bytes,
                          &layout->reserve_channel_stride) ||
      !fft_causal_size_product((size_t)dim,
                               layout->reserve_channel_stride,
                               &layout->reserve_bytes))
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;

  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnLongFFTCausalConv1dGetBufferSizes(
    int batch, int dim, int seq_len, int kernel_size,
    cudnnDataType_t data_type, size_t *workspace_size_in_bytes,
    size_t *reserve_space_size_in_bytes) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = CUDNN_STATUS_SUCCESS;
  struct fft_causal_long_layout layout;
  if (!workspace_size_in_bytes || !reserve_space_size_in_bytes) {
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    goto done;
  }
  *workspace_size_in_bytes = 0;
  *reserve_space_size_in_bytes = 0;
  if (cudnnGetVersion() != NVK_CUDNN_LONGFFT_CAUSAL_VERSION) {
    status = CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH;
    goto done;
  }
  status = fft_causal_long_make_layout(batch, dim, seq_len, kernel_size,
                                       data_type, &layout);
  if (status == CUDNN_STATUS_SUCCESS) {
    *workspace_size_in_bytes = layout.workspace_bytes;
    *reserve_space_size_in_bytes = layout.reserve_bytes;
  }
done:
  nvk_cudnn_error_record(status,
                         "cudnnLongFFTCausalConv1dGetBufferSizes", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnLongFFTCausalConv1dForward(
    cudaStream_t stream, const void *x, const void *weight, void *y,
    int batch, int dim, int seq_len, int kernel_size,
    cudnnDataType_t data_type, void *workspace, size_t workspace_size,
    void *reserve_space, size_t reserve_space_size) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = CUDNN_STATUS_SUCCESS;
  struct fft_causal_long_layout layout = {0};
  struct fft_causal_module_cache *module = NULL;
  struct fft_causal_plan_cache *plans = NULL;
  bool call_lock_held = false;
  CUcontext context = NULL;
  CUdevice device = 0;
  CUresult driver_result = CUDA_SUCCESS;
  unsigned long long context_id = 0;
  int compute_major = 0, compute_minor = 0;
  CUstreamCaptureStatus capture_status = CU_STREAM_CAPTURE_STATUS_NONE;
  bool capturing = false;
  cufftResult cufft_result = CUFFT_SUCCESS;
  uint64_t element_count = 0;
  size_t input_bytes = 0, weight_bytes = 0;

  if (cudnnGetVersion() != NVK_CUDNN_LONGFFT_CAUSAL_VERSION) {
    status = CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH;
    goto done;
  }
  if (!x || !weight || !y || !workspace || !reserve_space) {
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    goto done;
  }
  status = fft_causal_long_make_layout(batch, dim, seq_len, kernel_size,
                                       data_type, &layout);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (workspace_size < layout.workspace_bytes ||
      reserve_space_size < layout.reserve_bytes) {
    status = CUDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT;
    goto done;
  }
  if (((uintptr_t)x & 15u) != 0 || ((uintptr_t)weight & 15u) != 0 ||
      ((uintptr_t)y & 15u) != 0 || ((uintptr_t)workspace & 15u) != 0 ||
      ((uintptr_t)reserve_space & 15u) != 0) {
    status = CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER;
    goto done;
  }
  if (!fft_causal_checked_product((uint64_t)(uint32_t)batch,
                                  (uint64_t)(uint32_t)dim, &element_count) ||
      !fft_causal_checked_product(element_count,
                                  (uint64_t)(uint32_t)seq_len,
                                  &element_count) ||
      element_count > SIZE_MAX / sizeof(float) ||
      !fft_causal_size_product((size_t)(uint32_t)dim,
                               (size_t)(uint32_t)kernel_size,
                               &weight_bytes) ||
      !fft_causal_size_product(weight_bytes, sizeof(float), &weight_bytes)) {
    status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    goto done;
  }
  input_bytes = (size_t)element_count * sizeof(float);
  status = fft_causal_validate_pointer(x, input_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = fft_causal_validate_pointer(weight, weight_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = fft_causal_validate_pointer(y, input_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = fft_causal_validate_pointer(workspace, layout.workspace_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = fft_causal_validate_pointer(reserve_space, layout.reserve_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (fft_causal_ranges_overlap(y, input_bytes, x, input_bytes) ||
      fft_causal_ranges_overlap(y, input_bytes, weight, weight_bytes) ||
      fft_causal_ranges_overlap(y, input_bytes, workspace,
                                layout.workspace_bytes) ||
      fft_causal_ranges_overlap(y, input_bytes, reserve_space,
                                layout.reserve_bytes) ||
      fft_causal_ranges_overlap(workspace, layout.workspace_bytes, x,
                                input_bytes) ||
      fft_causal_ranges_overlap(workspace, layout.workspace_bytes, weight,
                                weight_bytes) ||
      fft_causal_ranges_overlap(workspace, layout.workspace_bytes,
                                reserve_space, layout.reserve_bytes) ||
      fft_causal_ranges_overlap(reserve_space, layout.reserve_bytes, x,
                                input_bytes) ||
      fft_causal_ranges_overlap(reserve_space, layout.reserve_bytes, weight,
                                weight_bytes)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }

  driver_result = cuCtxGetCurrent(&context);
  if (driver_result != CUDA_SUCCESS) {
    status = fft_causal_map_driver_error(driver_result);
    goto done;
  }
  if (!context) {
    status = CUDNN_STATUS_NOT_INITIALIZED;
    goto done;
  }
  driver_result = cuCtxGetId(context, &context_id);
  if (driver_result == CUDA_SUCCESS)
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
  driver_result = cuStreamIsCapturing((CUstream)stream, &capture_status);
  if (driver_result != CUDA_SUCCESS) {
    status = fft_causal_map_driver_error(driver_result);
    goto done;
  }
  if (capture_status == CU_STREAM_CAPTURE_STATUS_INVALIDATED) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }
  capturing = capture_status == CU_STREAM_CAPTURE_STATUS_ACTIVE;

  status = fft_causal_get_module(!capturing, &module);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  pthread_mutex_lock(&g_fft_causal_call_lock);
  call_lock_held = true;
  status = fft_causal_get_plans(context, context_id, layout.fft_len, stream,
                                true, !capturing, &plans);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (plans->work_area_bytes !=
      layout.workspace_bytes - layout.plan_work_area_offset) {
    status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    goto done;
  }
  void *plan_work_area =
      (void *)((uintptr_t)workspace + layout.plan_work_area_offset);
  cufft_result = cufftSetWorkArea(plans->input_plan, plan_work_area);
  if (cufft_result == CUFFT_SUCCESS)
    cufft_result = cufftSetWorkArea(plans->inverse_plan, plan_work_area);
  if (cufft_result != CUFFT_SUCCESS) {
    status = fft_causal_map_cufft_error(cufft_result);
    goto done;
  }

  const CUdeviceptr workspace_base = (CUdeviceptr)(uintptr_t)workspace;
  const CUdeviceptr input_tiles = workspace_base;
  const CUdeviceptr filter_padded =
      workspace_base + layout.filter_padded_offset;
  const CUdeviceptr product_spectrum =
      workspace_base + layout.product_spectrum_offset;
  const CUdeviceptr convolution_tiles =
      workspace_base + layout.convolution_tiles_offset;
  const uint64_t bins = (uint64_t)(uint32_t)kernel_size + 1u;
  const uint64_t spectrum_stride_bytes =
      (uint64_t)layout.spectrum_stride_bins * sizeof(cufftComplex);
  const uint64_t data_spectrum_count = (uint64_t)(uint32_t)batch * bins;
  const uint64_t tile_stride_bytes =
      (uint64_t)(uint32_t)layout.fft_len * sizeof(float);

  for (int channel = 0; channel < dim && status == CUDNN_STATUS_SUCCESS;
       ++channel) {
    const CUdeviceptr reserve_channel =
        (CUdeviceptr)(uintptr_t)reserve_space +
        (uint64_t)(uint32_t)channel * layout.reserve_channel_stride;
    const CUdeviceptr input_spectrum = reserve_channel;
    const CUdeviceptr filter_spectrum =
        reserve_channel + layout.reserve_filter_offset;
    nvk_cudnn_longfft_causal_conv1d_params params = {0};
    params.x = (uint64_t)(uintptr_t)x;
    params.weight = (uint64_t)(uintptr_t)weight;
    params.y = (uint64_t)(uintptr_t)y;
    params.input_tiles = (uint64_t)input_tiles;
    params.input_spectrum = (uint64_t)input_spectrum;
    params.filter_padded = (uint64_t)filter_padded;
    params.filter_spectrum = (uint64_t)filter_spectrum;
    params.convolution_tiles = (uint64_t)convolution_tiles;
    params.product_spectrum = (uint64_t)product_spectrum;
    params.batch = (uint32_t)batch;
    params.dim = (uint32_t)dim;
    params.seq_len = (uint32_t)seq_len;
    params.kernel_size = (uint32_t)kernel_size;
    params.tile_count = 1u;
    params.fft_len = (uint32_t)layout.fft_len;
    params.channel = (uint32_t)channel;
    params.spectrum_stride_bins = layout.spectrum_stride_bins;
    params.conjugate_mode = NVK_CUDNN_LONGFFT_MULTIPLY_DIRECT;

    status = fft_causal_launch(module, module->prepare_filter, &params,
                               (uint64_t)(uint32_t)layout.fft_len, stream);
    if (status == CUDNN_STATUS_SUCCESS)
      status = fft_causal_launch(
          module, module->prepare_tiles, &params,
          (uint64_t)(uint32_t)batch * (uint64_t)(uint32_t)layout.fft_len,
          stream);
    for (int n = 0; n < batch && status == CUDNN_STATUS_SUCCESS; ++n) {
      const CUdeviceptr signal_tile =
          input_tiles + (uint64_t)(uint32_t)n * tile_stride_bytes;
      const CUdeviceptr signal_spectrum =
          input_spectrum + (uint64_t)(uint32_t)n * spectrum_stride_bytes;
      cufft_result = cufftExecR2C(
          plans->input_plan, (cufftReal *)(uintptr_t)signal_tile,
          (cufftComplex *)(uintptr_t)signal_spectrum);
      if (cufft_result != CUFFT_SUCCESS)
        status = fft_causal_map_cufft_error(cufft_result);
    }
    if (status == CUDNN_STATUS_SUCCESS) {
      cufft_result = cufftExecR2C(
          plans->input_plan, (cufftReal *)(uintptr_t)filter_padded,
          (cufftComplex *)(uintptr_t)filter_spectrum);
      if (cufft_result != CUFFT_SUCCESS)
        status = fft_causal_map_cufft_error(cufft_result);
    }
    if (status == CUDNN_STATUS_SUCCESS)
      status = fft_causal_launch(module, module->multiply, &params,
                                 data_spectrum_count, stream);
    for (int n = 0; n < batch && status == CUDNN_STATUS_SUCCESS; ++n) {
      const CUdeviceptr product =
          product_spectrum + (uint64_t)(uint32_t)n * spectrum_stride_bytes;
      const CUdeviceptr output_tile =
          convolution_tiles + (uint64_t)(uint32_t)n * tile_stride_bytes;
      cufft_result = cufftExecC2R(
          plans->inverse_plan, (cufftComplex *)(uintptr_t)product,
          (cufftReal *)(uintptr_t)output_tile);
      if (cufft_result != CUFFT_SUCCESS)
        status = fft_causal_map_cufft_error(cufft_result);
    }
    if (status == CUDNN_STATUS_SUCCESS)
      status = fft_causal_launch(
          module, module->combine, &params,
          (uint64_t)(uint32_t)batch * (uint64_t)(uint32_t)seq_len, stream);
  }

done:
  if (call_lock_held)
    pthread_mutex_unlock(&g_fft_causal_call_lock);
  nvk_cudnn_error_record(status, "cudnnLongFFTCausalConv1dForward", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnLongFFTCausalConv1dBackward(
    cudaStream_t stream, const void *dy, void *dx, void *dweight,
    int batch, int dim, int seq_len, int kernel_size,
    cudnnDataType_t data_type, void *workspace, size_t workspace_size,
    void *reserve_space, size_t reserve_space_size) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = CUDNN_STATUS_SUCCESS;
  struct fft_causal_long_layout layout = {0};
  struct fft_causal_module_cache *module = NULL;
  struct fft_causal_plan_cache *plans = NULL;
  bool call_lock_held = false;
  CUcontext context = NULL;
  CUdevice device = 0;
  CUresult driver_result = CUDA_SUCCESS;
  unsigned long long context_id = 0;
  int compute_major = 0, compute_minor = 0;
  CUstreamCaptureStatus capture_status = CU_STREAM_CAPTURE_STATUS_NONE;
  bool capturing = false;
  cufftResult cufft_result = CUFFT_SUCCESS;
  uint64_t element_count = 0;
  size_t tensor_bytes = 0, dweight_bytes = 0;

  if (cudnnGetVersion() != NVK_CUDNN_LONGFFT_CAUSAL_VERSION) {
    status = CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH;
    goto done;
  }
  if (!dy || !dx || !dweight || !workspace || !reserve_space) {
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    goto done;
  }
  status = fft_causal_long_make_layout(batch, dim, seq_len, kernel_size,
                                       data_type, &layout);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (workspace_size < layout.workspace_bytes ||
      reserve_space_size < layout.reserve_bytes) {
    status = CUDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT;
    goto done;
  }
  if (((uintptr_t)dy & 15u) != 0 || ((uintptr_t)dx & 15u) != 0 ||
      ((uintptr_t)dweight & 15u) != 0 || ((uintptr_t)workspace & 15u) != 0 ||
      ((uintptr_t)reserve_space & 15u) != 0) {
    status = CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER;
    goto done;
  }
  if (!fft_causal_checked_product((uint64_t)(uint32_t)batch,
                                  (uint64_t)(uint32_t)dim, &element_count) ||
      !fft_causal_checked_product(element_count,
                                  (uint64_t)(uint32_t)seq_len,
                                  &element_count) ||
      element_count > SIZE_MAX / sizeof(float) ||
      !fft_causal_size_product((size_t)(uint32_t)dim,
                               (size_t)(uint32_t)kernel_size,
                               &dweight_bytes) ||
      !fft_causal_size_product(dweight_bytes, sizeof(float), &dweight_bytes)) {
    status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    goto done;
  }
  tensor_bytes = (size_t)element_count * sizeof(float);
  status = fft_causal_validate_pointer(dy, tensor_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = fft_causal_validate_pointer(dx, tensor_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = fft_causal_validate_pointer(dweight, dweight_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = fft_causal_validate_pointer(workspace, layout.workspace_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = fft_causal_validate_pointer(reserve_space, layout.reserve_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (fft_causal_ranges_overlap(dy, tensor_bytes, dx, tensor_bytes) ||
      fft_causal_ranges_overlap(dy, tensor_bytes, dweight, dweight_bytes) ||
      fft_causal_ranges_overlap(dx, tensor_bytes, dweight, dweight_bytes) ||
      fft_causal_ranges_overlap(dy, tensor_bytes, workspace,
                                layout.workspace_bytes) ||
      fft_causal_ranges_overlap(dy, tensor_bytes, reserve_space,
                                layout.reserve_bytes) ||
      fft_causal_ranges_overlap(dx, tensor_bytes, workspace,
                                layout.workspace_bytes) ||
      fft_causal_ranges_overlap(dx, tensor_bytes, reserve_space,
                                layout.reserve_bytes) ||
      fft_causal_ranges_overlap(dweight, dweight_bytes, workspace,
                                layout.workspace_bytes) ||
      fft_causal_ranges_overlap(dweight, dweight_bytes, reserve_space,
                                layout.reserve_bytes) ||
      fft_causal_ranges_overlap(workspace, layout.workspace_bytes,
                                reserve_space, layout.reserve_bytes)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }

  driver_result = cuCtxGetCurrent(&context);
  if (driver_result != CUDA_SUCCESS) {
    status = fft_causal_map_driver_error(driver_result);
    goto done;
  }
  if (!context) {
    status = CUDNN_STATUS_NOT_INITIALIZED;
    goto done;
  }
  driver_result = cuCtxGetId(context, &context_id);
  if (driver_result == CUDA_SUCCESS)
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
  driver_result = cuStreamIsCapturing((CUstream)stream, &capture_status);
  if (driver_result != CUDA_SUCCESS) {
    status = fft_causal_map_driver_error(driver_result);
    goto done;
  }
  if (capture_status == CU_STREAM_CAPTURE_STATUS_INVALIDATED) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }
  capturing = capture_status == CU_STREAM_CAPTURE_STATUS_ACTIVE;

  status = fft_causal_get_module(!capturing, &module);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  pthread_mutex_lock(&g_fft_causal_call_lock);
  call_lock_held = true;
  status = fft_causal_get_plans(context, context_id, layout.fft_len, stream,
                                true, !capturing, &plans);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (plans->work_area_bytes >
      layout.workspace_bytes - layout.plan_work_area_offset) {
    status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    goto done;
  }
  void *plan_work_area =
      (void *)((uintptr_t)workspace + layout.plan_work_area_offset);
  cufft_result = cufftSetWorkArea(plans->input_plan, plan_work_area);
  if (cufft_result == CUFFT_SUCCESS)
    cufft_result = cufftSetWorkArea(plans->inverse_plan, plan_work_area);
  if (cufft_result != CUFFT_SUCCESS) {
    status = fft_causal_map_cufft_error(cufft_result);
    goto done;
  }

  const CUdeviceptr workspace_base = (CUdeviceptr)(uintptr_t)workspace;
  const CUdeviceptr dy_tiles = workspace_base;
  const CUdeviceptr dy_spectrum =
      workspace_base + layout.dy_spectrum_offset;
  const CUdeviceptr product_spectrum =
      workspace_base + layout.product_spectrum_offset;
  const CUdeviceptr convolution_tiles =
      workspace_base + layout.convolution_tiles_offset;
  const uint64_t bins = (uint64_t)(uint32_t)kernel_size + 1u;
  const uint64_t spectrum_stride_bytes =
      (uint64_t)layout.spectrum_stride_bins * sizeof(cufftComplex);
  const uint64_t spectrum_count = (uint64_t)(uint32_t)batch * bins;
  const uint64_t tile_stride_bytes =
      (uint64_t)(uint32_t)layout.fft_len * sizeof(float);

  for (int channel = 0; channel < dim && status == CUDNN_STATUS_SUCCESS;
       ++channel) {
    const CUdeviceptr reserve_channel =
        (CUdeviceptr)(uintptr_t)reserve_space +
        (uint64_t)(uint32_t)channel * layout.reserve_channel_stride;
    const CUdeviceptr saved_x_spectrum = reserve_channel;
    const CUdeviceptr saved_weight_spectrum =
        reserve_channel + layout.reserve_filter_offset;
    nvk_cudnn_longfft_causal_conv1d_params params = {0};
    params.x = (uint64_t)(uintptr_t)dy;
    params.y = (uint64_t)(uintptr_t)dx;
    params.input_tiles = (uint64_t)dy_tiles;
    params.input_spectrum = (uint64_t)dy_spectrum;
    params.filter_spectrum = (uint64_t)saved_weight_spectrum;
    params.convolution_tiles = (uint64_t)convolution_tiles;
    params.product_spectrum = (uint64_t)product_spectrum;
    params.batch = (uint32_t)batch;
    params.dim = (uint32_t)dim;
    params.seq_len = (uint32_t)seq_len;
    params.kernel_size = (uint32_t)kernel_size;
    params.tile_count = 1u;
    params.fft_len = (uint32_t)layout.fft_len;
    params.channel = (uint32_t)channel;
    params.spectrum_stride_bins = layout.spectrum_stride_bins;
    params.conjugate_mode = NVK_CUDNN_LONGFFT_MULTIPLY_CONJ_FILTER;

    status = fft_causal_launch(
        module, module->prepare_tiles, &params,
        (uint64_t)(uint32_t)batch * (uint64_t)(uint32_t)layout.fft_len,
        stream);
    for (int n = 0; n < batch && status == CUDNN_STATUS_SUCCESS; ++n) {
      const CUdeviceptr dy_tile =
          dy_tiles + (uint64_t)(uint32_t)n * tile_stride_bytes;
      const CUdeviceptr dy_row =
          dy_spectrum + (uint64_t)(uint32_t)n * spectrum_stride_bytes;
      cufft_result = cufftExecR2C(
          plans->input_plan, (cufftReal *)(uintptr_t)dy_tile,
          (cufftComplex *)(uintptr_t)dy_row);
      if (cufft_result != CUFFT_SUCCESS)
        status = fft_causal_map_cufft_error(cufft_result);
    }
    if (status == CUDNN_STATUS_SUCCESS)
      status = fft_causal_launch(module, module->multiply, &params,
                                 spectrum_count, stream);
    for (int n = 0; n < batch && status == CUDNN_STATUS_SUCCESS; ++n) {
      const CUdeviceptr product_row =
          product_spectrum + (uint64_t)(uint32_t)n * spectrum_stride_bytes;
      const CUdeviceptr dx_tile =
          convolution_tiles + (uint64_t)(uint32_t)n * tile_stride_bytes;
      cufft_result = cufftExecC2R(
          plans->inverse_plan, (cufftComplex *)(uintptr_t)product_row,
          (cufftReal *)(uintptr_t)dx_tile);
      if (cufft_result != CUFFT_SUCCESS)
        status = fft_causal_map_cufft_error(cufft_result);
    }
    if (status == CUDNN_STATUS_SUCCESS)
      status = fft_causal_launch(
          module, module->combine, &params,
          (uint64_t)(uint32_t)batch * (uint64_t)(uint32_t)seq_len, stream);

    if (status != CUDNN_STATUS_SUCCESS)
      break;
    params.y = 0;
    params.input_spectrum = (uint64_t)saved_x_spectrum;
    params.filter_spectrum = (uint64_t)dy_spectrum;
    params.filter_stride_bins = layout.spectrum_stride_bins;
    params.dweight = (uint64_t)(uintptr_t)dweight;
    params.conjugate_mode = NVK_CUDNN_LONGFFT_MULTIPLY_CONJ_INPUT;
    status = fft_causal_launch(module, module->multiply, &params,
                               spectrum_count, stream);
    for (int n = 0; n < batch && status == CUDNN_STATUS_SUCCESS; ++n) {
      const CUdeviceptr product_row =
          product_spectrum + (uint64_t)(uint32_t)n * spectrum_stride_bytes;
      const CUdeviceptr product_tile =
          convolution_tiles + (uint64_t)(uint32_t)n * tile_stride_bytes;
      cufft_result = cufftExecC2R(
          plans->inverse_plan, (cufftComplex *)(uintptr_t)product_row,
          (cufftReal *)(uintptr_t)product_tile);
      if (cufft_result != CUFFT_SUCCESS)
        status = fft_causal_map_cufft_error(cufft_result);
    }
    if (status == CUDNN_STATUS_SUCCESS)
      status = fft_causal_launch(module, module->reduce_dweight, &params,
                                 (uint64_t)(uint32_t)kernel_size, stream);
  }

done:
  if (call_lock_held)
    pthread_mutex_unlock(&g_fft_causal_call_lock);
  nvk_cudnn_error_record(status, "cudnnLongFFTCausalConv1dBackward", NULL);
  return status;
}
