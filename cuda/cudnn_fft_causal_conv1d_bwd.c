#define _DARWIN_C_SOURCE 1
#include "cuda_subset.h"
#include "cudnn_api_lock.h"
#include "cudnn_error_internal.h"
#include "cudnn_pooling_internal.h"
#include "include/cudnn_fft_causal_conv1d_backward.h"
#include "include/cufft.h"
#include "kernels/cudnn/fft_causal_conv1d_backward_f32_abi.h"

#include <dlfcn.h>
#include <limits.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define NVK_CUDNN_FFT_CAUSAL_BWD_CUBIN_ENV \
  "NVK_CUDNN_FFT_CAUSAL_CONV1D_BWD_CUBIN"
#define NVK_CUDNN_FFT_CAUSAL_BWD_MAX_ELEMENTS UINT64_C(0x80000000)
#define NVK_CUDNN_FFT_CAUSAL_BWD_VERSION ((size_t)92801)

enum fft_causal_bwd_kernel {
  FFT_BWD_PREPARE_FILTER = 0,
  FFT_BWD_PREPARE_DX_WINDOW,
  FFT_BWD_MULTIPLY_DX,
  FFT_BWD_WRITE_DX,
  FFT_BWD_PREPARE_DW_X,
  FFT_BWD_PREPARE_DW_DY,
  FFT_BWD_MULTIPLY_DW,
  FFT_BWD_STORE_DW_PARTIAL,
  FFT_BWD_REDUCE_DW,
  FFT_BWD_KERNEL_COUNT
};

struct fft_causal_bwd_module_cache {
  CUcontext context;
  unsigned long long context_id;
  CUmodule module;
  CUfunction functions[FFT_BWD_KERNEL_COUNT];
  uint32_t max_grid_x;
  struct fft_causal_bwd_module_cache *next;
};

struct fft_causal_bwd_plan_cache {
  CUcontext context;
  unsigned long long context_id;
  int fft_len;
  cufftHandle input_plan;
  cufftHandle inverse_plan;
  struct fft_causal_bwd_plan_cache *next;
};

static const char *const g_fft_causal_bwd_kernel_names[] = {
    "nvk_cudnn_fft_causal_conv1d_bwd_prepare_filter_f32_v1",
    "nvk_cudnn_fft_causal_conv1d_bwd_prepare_dx_window_f32_v1",
    "nvk_cudnn_fft_causal_conv1d_bwd_multiply_dx_f32_v1",
    "nvk_cudnn_fft_causal_conv1d_bwd_write_dx_f32_v1",
    "nvk_cudnn_fft_causal_conv1d_bwd_prepare_dw_x_f32_v1",
    "nvk_cudnn_fft_causal_conv1d_bwd_prepare_dw_dy_f32_v1",
    "nvk_cudnn_fft_causal_conv1d_bwd_multiply_dw_f32_v1",
    "nvk_cudnn_fft_causal_conv1d_bwd_store_dw_partial_f32_v1",
    "nvk_cudnn_fft_causal_conv1d_bwd_reduce_dw_f32_v1"};

static struct fft_causal_bwd_module_cache *g_fft_causal_bwd_modules;
static struct fft_causal_bwd_plan_cache *g_fft_causal_bwd_plans;
static pthread_mutex_t g_fft_causal_bwd_modules_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_fft_causal_bwd_call_lock = PTHREAD_MUTEX_INITIALIZER;

static cudnnStatus_t fft_causal_bwd_map_driver_error(CUresult result) {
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

static cudnnStatus_t fft_causal_bwd_map_cufft_error(cufftResult result) {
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

static bool fft_causal_bwd_checked_product(uint64_t a, uint64_t b,
                                           uint64_t *product) {
  if (!product || a == 0 || b == 0 || a > UINT64_MAX / b)
    return false;
  *product = a * b;
  return *product <= NVK_CUDNN_FFT_CAUSAL_BWD_MAX_ELEMENTS &&
         *product <= SIZE_MAX / sizeof(float);
}

static bool fft_causal_bwd_find_kernel_path(char *path, size_t capacity) {
  const char *override = getenv(NVK_CUDNN_FFT_CAUSAL_BWD_CUBIN_ENV);
  if (override && *override) {
    const int length = snprintf(path, capacity, "%s", override);
    return length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0;
  }
  Dl_info info;
  char library_path[PATH_MAX];
  if (dladdr((const void *)(uintptr_t)cudnnFFTCausalConv1dBackward, &info) == 0 ||
      !info.dli_fname || strlen(info.dli_fname) >= sizeof(library_path))
    return false;
  memcpy(library_path, info.dli_fname, strlen(info.dli_fname) + 1u);
  char *slash = strrchr(library_path, '/');
  if (!slash)
    return false;
  *slash = '\0';
  static const char *const candidates[] = {
      "../kernels/cudnn/fft_causal_conv1d_backward_f32.sm_86.cubin",
      "../../kernels/cudnn/fft_causal_conv1d_backward_f32.sm_86.cubin",
      "../cuda/kernels/cudnn/fft_causal_conv1d_backward_f32.sm_86.cubin",
      "kernels/cudnn/fft_causal_conv1d_backward_f32.sm_86.cubin",
      "../share/nvk-cuda/kernels/cudnn/fft_causal_conv1d_backward_f32.sm_86.cubin"};
  for (size_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); ++i) {
    const int length =
        snprintf(path, capacity, "%s/%s", library_path, candidates[i]);
    if (length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0)
      return true;
  }
  return false;
}

static cudnnStatus_t fft_causal_bwd_validate_kernel_abi(CUfunction function) {
  uint32_t count = 0;
  size_t offset = 0, size = 0;
  CUresult result = nvkCuFunctionGetParameterCount(function, &count);
  if (result == CUDA_SUCCESS && count == 1)
    result = cuFuncGetParamInfo(function, 0, &offset, &size);
  if (result != CUDA_SUCCESS)
    return fft_causal_bwd_map_driver_error(result);
  if (count != 1 || offset != 0 ||
      size != sizeof(nvk_cudnn_fft_causal_conv1d_backward_params))
    return CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH;
  return CUDNN_STATUS_SUCCESS;
}

static void fft_causal_bwd_discard_destroyed_contexts(void) {
  struct fft_causal_bwd_module_cache **link = &g_fft_causal_bwd_modules;
  while (*link) {
    struct fft_causal_bwd_module_cache *entry = *link;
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

static cudnnStatus_t fft_causal_bwd_get_module(
    bool allow_load, struct fft_causal_bwd_module_cache **cache_out) {
  if (!cache_out)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  *cache_out = NULL;
  CUcontext context = NULL;
  CUresult result = cuCtxGetCurrent(&context);
  if (result != CUDA_SUCCESS)
    return fft_causal_bwd_map_driver_error(result);
  if (!context)
    return CUDNN_STATUS_NOT_INITIALIZED;
  unsigned long long context_id = 0;
  result = cuCtxGetId(context, &context_id);
  if (result != CUDA_SUCCESS)
    return fft_causal_bwd_map_driver_error(result);

  pthread_mutex_lock(&g_fft_causal_bwd_modules_lock);
  fft_causal_bwd_discard_destroyed_contexts();
  for (struct fft_causal_bwd_module_cache *entry = g_fft_causal_bwd_modules;
       entry; entry = entry->next) {
    if (entry->context == context && entry->context_id == context_id) {
      *cache_out = entry;
      pthread_mutex_unlock(&g_fft_causal_bwd_modules_lock);
      return CUDNN_STATUS_SUCCESS;
    }
  }
  if (!allow_load) {
    pthread_mutex_unlock(&g_fft_causal_bwd_modules_lock);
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
    pthread_mutex_unlock(&g_fft_causal_bwd_modules_lock);
    return fft_causal_bwd_map_driver_error(result);
  }
  if (max_grid_x <= 0 ||
      max_threads < (int)NVK_CUDNN_FFT_CAUSAL_BWD_BLOCK_SIZE) {
    pthread_mutex_unlock(&g_fft_causal_bwd_modules_lock);
    return CUDNN_STATUS_NOT_SUPPORTED;
  }

  char path[PATH_MAX];
  if (!fft_causal_bwd_find_kernel_path(path, sizeof(path))) {
    pthread_mutex_unlock(&g_fft_causal_bwd_modules_lock);
    return CUDNN_STATUS_NOT_SUPPORTED;
  }
  struct fft_causal_bwd_module_cache *entry = calloc(1, sizeof(*entry));
  if (!entry) {
    pthread_mutex_unlock(&g_fft_causal_bwd_modules_lock);
    return CUDNN_STATUS_INTERNAL_ERROR_HOST_ALLOCATION_FAILED;
  }
  result = cuModuleLoad(&entry->module, path);
  if (result != CUDA_SUCCESS)
    goto load_failed;

  for (int i = 0; i < FFT_BWD_KERNEL_COUNT; ++i) {
    result = cuModuleGetFunction(&entry->functions[i], entry->module,
                                 g_fft_causal_bwd_kernel_names[i]);
    if (result != CUDA_SUCCESS)
      goto load_failed_with_module;
    const cudnnStatus_t abi_status =
        fft_causal_bwd_validate_kernel_abi(entry->functions[i]);
    if (abi_status != CUDNN_STATUS_SUCCESS) {
      (void)cuModuleUnload(entry->module);
      free(entry);
      pthread_mutex_unlock(&g_fft_causal_bwd_modules_lock);
      return abi_status;
    }
  }

  entry->context = context;
  entry->context_id = context_id;
  entry->max_grid_x = (uint32_t)max_grid_x;
  entry->next = g_fft_causal_bwd_modules;
  g_fft_causal_bwd_modules = entry;
  *cache_out = entry;
  pthread_mutex_unlock(&g_fft_causal_bwd_modules_lock);
  return CUDNN_STATUS_SUCCESS;

load_failed_with_module:
  (void)cuModuleUnload(entry->module);
load_failed: {
  const cudnnStatus_t status = fft_causal_bwd_map_driver_error(result);
  free(entry);
  pthread_mutex_unlock(&g_fft_causal_bwd_modules_lock);
  return status;
}
}

static cudnnStatus_t fft_causal_bwd_launch(
    struct fft_causal_bwd_module_cache *cache,
    enum fft_causal_bwd_kernel kernel,
    const nvk_cudnn_fft_causal_conv1d_backward_params *params,
    uint64_t work_items, cudaStream_t stream) {
  if (!cache || kernel < 0 || kernel >= FFT_BWD_KERNEL_COUNT || !params ||
      work_items == 0)
    return CUDNN_STATUS_BAD_PARAM;
  const uint64_t block = NVK_CUDNN_FFT_CAUSAL_BWD_BLOCK_SIZE;
  uint64_t grid = (work_items + block - 1u) / block;
  if (grid > cache->max_grid_x)
    grid = cache->max_grid_x;
  if (grid == 0)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  void *arguments[] = {(void *)params};
  return fft_causal_bwd_map_driver_error(cuLaunchKernel(
      cache->functions[kernel], (unsigned int)grid, 1, 1, (unsigned int)block,
      1, 1, 0, (CUstream)stream, arguments, NULL));
}

static cudnnStatus_t fft_causal_bwd_validate_pointer(const void *pointer,
                                                      size_t bytes) {
  if (!pointer)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  if (((uintptr_t)pointer & 15u) != 0)
    return CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER;
  return nvk_cudnn_pooling_internal_validate_device_span(pointer, bytes);
}

static bool fft_causal_bwd_ranges_overlap(const void *left, size_t left_bytes,
                                          const void *right,
                                          size_t right_bytes) {
  return nvk_cudnn_pooling_internal_ranges_overlap(left, left_bytes, right,
                                                   right_bytes);
}

static cudnnStatus_t fft_causal_bwd_validate_shape(
    int batch, int dim, int seq_len, int kernel_size, cudnnDataType_t type,
    uint64_t *element_count, uint64_t *filter_count,
    uint64_t *batch_tile_count) {
  if (type != CUDNN_DATA_FLOAT)
    return CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
  if (batch <= 0 || dim <= 0 || seq_len <= 0)
    return CUDNN_STATUS_BAD_PARAM;
  if (kernel_size < 128 || kernel_size > 8192 ||
      (kernel_size & (kernel_size - 1)) != 0 || seq_len < kernel_size ||
      seq_len % kernel_size != 0)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;

  const uint64_t tile_count = (uint64_t)(uint32_t)seq_len /
                              (uint64_t)(uint32_t)kernel_size;
  uint64_t batch_dim = 0, partial_count = 0;
  if (!fft_causal_bwd_checked_product((uint64_t)(uint32_t)batch,
                                      (uint64_t)(uint32_t)dim, &batch_dim) ||
      !fft_causal_bwd_checked_product(
          batch_dim, (uint64_t)(uint32_t)seq_len, element_count) ||
      !fft_causal_bwd_checked_product((uint64_t)(uint32_t)dim,
                                      (uint64_t)(uint32_t)kernel_size,
                                      filter_count) ||
      !fft_causal_bwd_checked_product((uint64_t)(uint32_t)batch, tile_count,
                                      batch_tile_count) ||
      !fft_causal_bwd_checked_product(
          *batch_tile_count,
          (uint64_t)(uint32_t)dim * (uint64_t)(uint32_t)kernel_size,
          &partial_count) ||
      partial_count != *element_count || *batch_tile_count > INT_MAX)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  return CUDNN_STATUS_SUCCESS;
}

static void fft_causal_bwd_discard_destroyed_plan_contexts(void) {
  struct fft_causal_bwd_plan_cache **link = &g_fft_causal_bwd_plans;
  while (*link) {
    struct fft_causal_bwd_plan_cache *entry = *link;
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

static cudnnStatus_t fft_causal_bwd_get_plans(
    CUcontext context, unsigned long long context_id, int fft_len,
    cudaStream_t stream, bool allow_create,
    struct fft_causal_bwd_plan_cache **cache_out) {
  if (!cache_out)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  *cache_out = NULL;
  fft_causal_bwd_discard_destroyed_plan_contexts();
  struct fft_causal_bwd_plan_cache *entry = NULL;
  for (struct fft_causal_bwd_plan_cache *candidate = g_fft_causal_bwd_plans;
       candidate; candidate = candidate->next) {
    if (candidate->context == context &&
        candidate->context_id == context_id &&
        candidate->fft_len == fft_len) {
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
    entry->next = g_fft_causal_bwd_plans;
    g_fft_causal_bwd_plans = entry;
  }
  if (!allow_create && (!entry->input_plan || !entry->inverse_plan))
    return CUDNN_STATUS_NOT_SUPPORTED;

  cufftResult result = CUFFT_SUCCESS;
  if (!entry->input_plan)
    result = cufftPlan1d(&entry->input_plan, fft_len, CUFFT_R2C, 1);
  if (result == CUFFT_SUCCESS && entry->input_plan)
    result = cufftSetStream(entry->input_plan, stream);
  if (result == CUFFT_SUCCESS && !entry->inverse_plan)
    result = cufftPlan1d(&entry->inverse_plan, fft_len, CUFFT_C2R, 1);
  if (result == CUFFT_SUCCESS && entry->inverse_plan)
    result = cufftSetStream(entry->inverse_plan, stream);
  if (result != CUFFT_SUCCESS)
    return fft_causal_bwd_map_cufft_error(result);
  if (entry->input_plan && entry->inverse_plan) {
    *cache_out = entry;
    return CUDNN_STATUS_SUCCESS;
  }
  return CUDNN_STATUS_EXECUTION_FAILED;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnFFTCausalConv1dBackward(
    cudaStream_t stream, const void *x, const void *weight, const void *dy,
    void *dx, void *dweight, int batch, int dim, int seq_len, int kernel_size,
    cudnnDataType_t data_type) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = CUDNN_STATUS_SUCCESS;
  struct fft_causal_bwd_plan_cache *plans = NULL;
  CUdeviceptr fft_input = 0, fft_output = 0, spectrum_a = 0, spectrum_b = 0;
  CUdeviceptr filter_padded = 0, filter_spectrum = 0, dweight_partials = 0;
  bool call_lock_held = false;
  CUresult driver_result = CUDA_SUCCESS;
  cufftResult cufft_result = CUFFT_SUCCESS;

  if (cudnnGetVersion() != NVK_CUDNN_FFT_CAUSAL_BWD_VERSION) {
    status = CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH;
    goto done;
  }
  if (!x || !weight || !dy || !dx || !dweight) {
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    goto done;
  }

  uint64_t element_count = 0, filter_count = 0, batch_tile_count = 0;
  status = fft_causal_bwd_validate_shape(batch, dim, seq_len, kernel_size,
                                         data_type, &element_count,
                                         &filter_count, &batch_tile_count);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  const uint64_t fft_len = (uint64_t)(uint32_t)kernel_size * 2u;
  const uint64_t half_len = (uint64_t)(uint32_t)kernel_size + 1u;
  if (fft_len > INT_MAX || half_len > INT_MAX ||
      element_count > SIZE_MAX / sizeof(float) ||
      filter_count > SIZE_MAX / sizeof(float) ||
      half_len > SIZE_MAX / sizeof(cufftComplex))
    {
      status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
      goto done;
    }

  const size_t element_bytes = (size_t)element_count * sizeof(float);
  const size_t filter_bytes = (size_t)filter_count * sizeof(float);
  const size_t fft_real_bytes = (size_t)fft_len * sizeof(float);
  const size_t fft_complex_bytes = (size_t)half_len * sizeof(cufftComplex);
  const size_t partial_bytes = element_bytes;
  status = fft_causal_bwd_validate_pointer(x, element_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = fft_causal_bwd_validate_pointer(weight, filter_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = fft_causal_bwd_validate_pointer(dy, element_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = fft_causal_bwd_validate_pointer(dx, element_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = fft_causal_bwd_validate_pointer(dweight, filter_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  if (fft_causal_bwd_ranges_overlap(dx, element_bytes, x, element_bytes) ||
      fft_causal_bwd_ranges_overlap(dx, element_bytes, weight, filter_bytes) ||
      fft_causal_bwd_ranges_overlap(dx, element_bytes, dy, element_bytes) ||
      fft_causal_bwd_ranges_overlap(dx, element_bytes, dweight, filter_bytes) ||
      fft_causal_bwd_ranges_overlap(dweight, filter_bytes, x, element_bytes) ||
      fft_causal_bwd_ranges_overlap(dweight, filter_bytes, weight,
                                    filter_bytes) ||
      fft_causal_bwd_ranges_overlap(dweight, filter_bytes, dy, element_bytes)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }

  CUcontext context = NULL;
  driver_result = cuCtxGetCurrent(&context);
  if (driver_result != CUDA_SUCCESS) {
    status = fft_causal_bwd_map_driver_error(driver_result);
    goto done;
  }
  if (!context) {
    status = CUDNN_STATUS_NOT_INITIALIZED;
    goto done;
  }
  unsigned long long context_id = 0;
  driver_result = cuCtxGetId(context, &context_id);
  if (driver_result != CUDA_SUCCESS) {
    status = fft_causal_bwd_map_driver_error(driver_result);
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
    status = fft_causal_bwd_map_driver_error(driver_result);
    goto done;
  }
  if (compute_major != 8 || compute_minor != 6) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }

  CUstreamCaptureStatus capture_status = CU_STREAM_CAPTURE_STATUS_NONE;
  driver_result = cuStreamIsCapturing((CUstream)stream, &capture_status);
  if (driver_result != CUDA_SUCCESS) {
    status = fft_causal_bwd_map_driver_error(driver_result);
    goto done;
  }
  if (capture_status == CU_STREAM_CAPTURE_STATUS_INVALIDATED) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }
  const bool capturing = capture_status == CU_STREAM_CAPTURE_STATUS_ACTIVE;
  struct fft_causal_bwd_module_cache *module = NULL;
  status = fft_causal_bwd_get_module(!capturing, &module);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  pthread_mutex_lock(&g_fft_causal_bwd_call_lock);
  call_lock_held = true;
  status = fft_causal_bwd_get_plans(context, context_id, (int)fft_len, stream,
                                    !capturing, &plans);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  driver_result = cuMemAllocAsync(&fft_input, fft_real_bytes, (CUstream)stream);
  if (driver_result == CUDA_SUCCESS)
    driver_result =
        cuMemAllocAsync(&fft_output, fft_real_bytes, (CUstream)stream);
  if (driver_result == CUDA_SUCCESS)
    driver_result =
        cuMemAllocAsync(&spectrum_a, fft_complex_bytes, (CUstream)stream);
  if (driver_result == CUDA_SUCCESS)
    driver_result =
        cuMemAllocAsync(&spectrum_b, fft_complex_bytes, (CUstream)stream);
  if (driver_result == CUDA_SUCCESS)
    driver_result =
        cuMemAllocAsync(&filter_padded, fft_real_bytes, (CUstream)stream);
  if (driver_result == CUDA_SUCCESS)
    driver_result =
        cuMemAllocAsync(&filter_spectrum, fft_complex_bytes, (CUstream)stream);
  if (driver_result == CUDA_SUCCESS)
    driver_result = cuMemAllocAsync(&dweight_partials, partial_bytes,
                                    (CUstream)stream);
  if (driver_result != CUDA_SUCCESS) {
    status = fft_causal_bwd_map_driver_error(driver_result);
    goto done;
  }

  for (int channel = 0; channel < dim && status == CUDNN_STATUS_SUCCESS;
       ++channel) {
    nvk_cudnn_fft_causal_conv1d_backward_params p = {0};
    p.x = (uint64_t)(uintptr_t)x;
    p.weight = (uint64_t)(uintptr_t)weight;
    p.dy = (uint64_t)(uintptr_t)dy;
    p.dx = (uint64_t)(uintptr_t)dx;
    p.dweight = (uint64_t)(uintptr_t)dweight;
    p.fft_input = (uint64_t)fft_input;
    p.fft_output = (uint64_t)fft_output;
    p.spectrum_a = (uint64_t)spectrum_a;
    p.spectrum_b = (uint64_t)spectrum_b;
    p.filter_padded = (uint64_t)filter_padded;
    p.filter_spectrum = (uint64_t)filter_spectrum;
    p.dweight_partials = (uint64_t)dweight_partials;
    p.batch = (uint32_t)batch;
    p.dim = (uint32_t)dim;
    p.seq_len = (uint32_t)seq_len;
    p.kernel_size = (uint32_t)kernel_size;
    p.tile_count = (uint32_t)(seq_len / kernel_size);
    p.fft_len = (uint32_t)fft_len;
    p.channel = (uint32_t)channel;

    status = fft_causal_bwd_launch(module, FFT_BWD_PREPARE_FILTER, &p,
                                   fft_len, stream);
    if (status == CUDNN_STATUS_SUCCESS) {
      cufft_result = cufftExecR2C(
          plans->input_plan, (cufftReal *)(uintptr_t)filter_padded,
          (cufftComplex *)(uintptr_t)filter_spectrum);
      if (cufft_result != CUFFT_SUCCESS)
        status = fft_causal_bwd_map_cufft_error(cufft_result);
    }

    for (uint32_t batch_index = 0;
         batch_index < (uint32_t)batch && status == CUDNN_STATUS_SUCCESS;
         ++batch_index) {
      p.batch_index = batch_index;
      for (uint32_t tile = 0;
           tile < p.tile_count && status == CUDNN_STATUS_SUCCESS; ++tile) {
        p.tile = tile;
        status = fft_causal_bwd_launch(module, FFT_BWD_PREPARE_DX_WINDOW, &p,
                                       fft_len, stream);
        if (status == CUDNN_STATUS_SUCCESS)
          cufft_result = cufftExecR2C(
              plans->input_plan, (cufftReal *)(uintptr_t)fft_input,
              (cufftComplex *)(uintptr_t)spectrum_a);
        if (status == CUDNN_STATUS_SUCCESS && cufft_result != CUFFT_SUCCESS)
          status = fft_causal_bwd_map_cufft_error(cufft_result);
        if (status == CUDNN_STATUS_SUCCESS)
          status = fft_causal_bwd_launch(module, FFT_BWD_MULTIPLY_DX, &p,
                                         half_len, stream);
        if (status == CUDNN_STATUS_SUCCESS)
          cufft_result = cufftExecC2R(
              plans->inverse_plan, (cufftComplex *)(uintptr_t)spectrum_a,
              (cufftReal *)(uintptr_t)fft_output);
        if (status == CUDNN_STATUS_SUCCESS && cufft_result != CUFFT_SUCCESS)
          status = fft_causal_bwd_map_cufft_error(cufft_result);
        if (status == CUDNN_STATUS_SUCCESS)
          status = fft_causal_bwd_launch(module, FFT_BWD_WRITE_DX, &p,
                                         kernel_size, stream);

        if (status == CUDNN_STATUS_SUCCESS)
          status = fft_causal_bwd_launch(module, FFT_BWD_PREPARE_DW_X, &p,
                                         fft_len, stream);
        if (status == CUDNN_STATUS_SUCCESS)
          cufft_result = cufftExecR2C(
              plans->input_plan, (cufftReal *)(uintptr_t)fft_input,
              (cufftComplex *)(uintptr_t)spectrum_a);
        if (status == CUDNN_STATUS_SUCCESS && cufft_result != CUFFT_SUCCESS)
          status = fft_causal_bwd_map_cufft_error(cufft_result);
        if (status == CUDNN_STATUS_SUCCESS)
          status = fft_causal_bwd_launch(module, FFT_BWD_PREPARE_DW_DY, &p,
                                         fft_len, stream);
        if (status == CUDNN_STATUS_SUCCESS)
          cufft_result = cufftExecR2C(
              plans->input_plan, (cufftReal *)(uintptr_t)fft_input,
              (cufftComplex *)(uintptr_t)spectrum_b);
        if (status == CUDNN_STATUS_SUCCESS && cufft_result != CUFFT_SUCCESS)
          status = fft_causal_bwd_map_cufft_error(cufft_result);
        if (status == CUDNN_STATUS_SUCCESS)
          status = fft_causal_bwd_launch(module, FFT_BWD_MULTIPLY_DW, &p,
                                         half_len, stream);
        if (status == CUDNN_STATUS_SUCCESS)
          cufft_result = cufftExecC2R(
              plans->inverse_plan, (cufftComplex *)(uintptr_t)spectrum_a,
              (cufftReal *)(uintptr_t)fft_output);
        if (status == CUDNN_STATUS_SUCCESS && cufft_result != CUFFT_SUCCESS)
          status = fft_causal_bwd_map_cufft_error(cufft_result);
        if (status == CUDNN_STATUS_SUCCESS)
          status = fft_causal_bwd_launch(module, FFT_BWD_STORE_DW_PARTIAL, &p,
                                         kernel_size, stream);
      }
    }
    if (status == CUDNN_STATUS_SUCCESS)
      status = fft_causal_bwd_launch(module, FFT_BWD_REDUCE_DW, &p,
                                     kernel_size, stream);
  }

done:
  if (dweight_partials) {
    driver_result = cuMemFreeAsync(dweight_partials, (CUstream)stream);
    if (status == CUDNN_STATUS_SUCCESS && driver_result != CUDA_SUCCESS)
      status = fft_causal_bwd_map_driver_error(driver_result);
  }
  if (filter_spectrum) {
    driver_result = cuMemFreeAsync(filter_spectrum, (CUstream)stream);
    if (status == CUDNN_STATUS_SUCCESS && driver_result != CUDA_SUCCESS)
      status = fft_causal_bwd_map_driver_error(driver_result);
  }
  if (filter_padded) {
    driver_result = cuMemFreeAsync(filter_padded, (CUstream)stream);
    if (status == CUDNN_STATUS_SUCCESS && driver_result != CUDA_SUCCESS)
      status = fft_causal_bwd_map_driver_error(driver_result);
  }
  if (spectrum_b) {
    driver_result = cuMemFreeAsync(spectrum_b, (CUstream)stream);
    if (status == CUDNN_STATUS_SUCCESS && driver_result != CUDA_SUCCESS)
      status = fft_causal_bwd_map_driver_error(driver_result);
  }
  if (spectrum_a) {
    driver_result = cuMemFreeAsync(spectrum_a, (CUstream)stream);
    if (status == CUDNN_STATUS_SUCCESS && driver_result != CUDA_SUCCESS)
      status = fft_causal_bwd_map_driver_error(driver_result);
  }
  if (fft_output) {
    driver_result = cuMemFreeAsync(fft_output, (CUstream)stream);
    if (status == CUDNN_STATUS_SUCCESS && driver_result != CUDA_SUCCESS)
      status = fft_causal_bwd_map_driver_error(driver_result);
  }
  if (fft_input) {
    driver_result = cuMemFreeAsync(fft_input, (CUstream)stream);
    if (status == CUDNN_STATUS_SUCCESS && driver_result != CUDA_SUCCESS)
      status = fft_causal_bwd_map_driver_error(driver_result);
  }
  if (call_lock_held)
    pthread_mutex_unlock(&g_fft_causal_bwd_call_lock);
  return status;
}
