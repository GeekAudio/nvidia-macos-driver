#define _DARWIN_C_SOURCE 1
#include "cuda_subset.h"
#include "cudnn_api_lock.h"
#include "cudnn_error_internal.h"
#include "cudnn_pooling_internal.h"
#include "kernels/cudnn/im2col_f32_abi.h"

#include <dlfcn.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define NVK_CUDNN_IM2COL_KERNEL_ENV "NVK_CUDNN_IM2COL_CUBIN"
#define NVK_CUDNN_IM2COL_KERNEL_NAME "nvk_cudnn_im2col_f32_v1"
#define NVK_CUDNN_IM2COL_F16_KERNEL_NAME "nvk_cudnn_im2col_f16_v1"
#define NVK_CUDNN_IM2COL_BF16_KERNEL_NAME "nvk_cudnn_im2col_bf16_v1"
#define NVK_CUDNN_IM2COL_MAX_ELEMENTS UINT64_C(0x80000000)

struct im2col_module_cache {
  CUcontext context;
  unsigned long long context_id;
  CUmodule module;
  CUfunction function;
  CUfunction function_f16;
  CUfunction function_bf16;
  uint32_t max_grid_x;
  uint32_t max_threads_per_block;
  struct im2col_module_cache *next;
};

static struct im2col_module_cache *g_im2col_modules;

static bool validate_im2col_kernel_abi(CUfunction function,
                                       size_t expected_size) {
  if (!function)
    return false;
  uint32_t parameter_count = 0;
  size_t parameter_offset = 0;
  size_t parameter_size = 0;
  CUresult result = nvkCuFunctionGetParameterCount(function, &parameter_count);
  if (result != CUDA_SUCCESS || parameter_count != 1)
    return false;
  result = cuFuncGetParamInfo(function, 0, &parameter_offset, &parameter_size);
  return result == CUDA_SUCCESS && parameter_offset == 0 &&
         parameter_size == expected_size;
}

static void try_load_typed_im2col_kernel(CUmodule module, const char *name,
                                         CUfunction *function_out) {
  *function_out = NULL;
  CUfunction function = NULL;
  if (cuModuleGetFunction(&function, module, name) != CUDA_SUCCESS)
    return;
  if (validate_im2col_kernel_abi(function,
                                 sizeof(nvk_cudnn_im2col_storage_params)))
    *function_out = function;
}

static cudnnStatus_t map_driver_error(CUresult result) {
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

static bool find_im2col_kernel_path(char *path, size_t capacity) {
  const char *override = getenv(NVK_CUDNN_IM2COL_KERNEL_ENV);
  if (override && *override) {
    int length = snprintf(path, capacity, "%s", override);
    return length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0;
  }

  Dl_info info;
  char library_path[PATH_MAX];
  if (dladdr((const void *)(uintptr_t)cudnnIm2Col, &info) == 0 ||
      !info.dli_fname || strlen(info.dli_fname) >= sizeof(library_path))
    return false;
  memcpy(library_path, info.dli_fname, strlen(info.dli_fname) + 1u);
  char *slash = strrchr(library_path, '/');
  if (!slash)
    return false;
  *slash = '\0';

  static const char *const candidates[] = {
      "../kernels/cudnn/im2col_f32.sm_86.cubin",
      "../../kernels/cudnn/im2col_f32.sm_86.cubin",
      "../cuda/kernels/cudnn/im2col_f32.sm_86.cubin",
      "kernels/cudnn/im2col_f32.sm_86.cubin",
      "../share/nvk-cuda/kernels/cudnn/im2col_f32.sm_86.cubin"};
  for (size_t index = 0; index < sizeof(candidates) / sizeof(candidates[0]);
       ++index) {
    int length = snprintf(path, capacity, "%s/%s", library_path,
                          candidates[index]);
    if (length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0)
      return true;
  }
  return false;
}

static void discard_destroyed_contexts(void) {
  struct im2col_module_cache **link = &g_im2col_modules;
  while (*link) {
    struct im2col_module_cache *entry = *link;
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

static cudnnStatus_t ensure_im2col_kernel(
    struct im2col_module_cache **cache_out) {
  if (!cache_out)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  *cache_out = NULL;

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
  for (struct im2col_module_cache *entry = g_im2col_modules; entry;
       entry = entry->next) {
    if (entry->context == context && entry->context_id == context_id) {
      *cache_out = entry;
      return CUDNN_STATUS_SUCCESS;
    }
  }

  CUdevice device = 0;
  result = cuCtxGetDevice(&device);
  if (result != CUDA_SUCCESS)
    return map_driver_error(result);
  int max_grid_x = 0;
  int max_threads_per_block = 0;
  result = cuDeviceGetAttribute(&max_grid_x,
                                CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, device);
  if (result == CUDA_SUCCESS)
    result = cuDeviceGetAttribute(&max_threads_per_block,
                                  CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                                  device);
  if (result != CUDA_SUCCESS)
    return map_driver_error(result);
  if (max_grid_x <= 0 ||
      max_threads_per_block < (int)NVK_CUDNN_IM2COL_BLOCK_SIZE)
    return CUDNN_STATUS_NOT_SUPPORTED;

  char path[PATH_MAX];
  if (!find_im2col_kernel_path(path, sizeof(path)))
    return CUDNN_STATUS_NOT_SUPPORTED;
  struct im2col_module_cache *entry = calloc(1, sizeof(*entry));
  if (!entry)
    return CUDNN_STATUS_INTERNAL_ERROR_HOST_ALLOCATION_FAILED;
  result = cuModuleLoad(&entry->module, path);
  if (result != CUDA_SUCCESS)
    goto module_load_failed;
  result = cuModuleGetFunction(&entry->function, entry->module,
                               NVK_CUDNN_IM2COL_KERNEL_NAME);
  if (result != CUDA_SUCCESS) {
    (void)cuModuleUnload(entry->module);
    goto module_load_failed;
  }
  if (!validate_im2col_kernel_abi(
          entry->function, sizeof(nvk_cudnn_im2col_f32_params))) {
    result = CUDA_ERROR_INVALID_IMAGE;
    (void)cuModuleUnload(entry->module);
    goto module_load_failed;
  }
  /* Typed entries are optional so an older FP32-only CUBIN remains usable. */
  try_load_typed_im2col_kernel(entry->module, NVK_CUDNN_IM2COL_F16_KERNEL_NAME,
                               &entry->function_f16);
  try_load_typed_im2col_kernel(entry->module,
                               NVK_CUDNN_IM2COL_BF16_KERNEL_NAME,
                               &entry->function_bf16);

  entry->context = context;
  entry->context_id = context_id;
  entry->max_grid_x = (uint32_t)max_grid_x;
  entry->max_threads_per_block = (uint32_t)max_threads_per_block;
  entry->next = g_im2col_modules;
  g_im2col_modules = entry;
  *cache_out = entry;
  return CUDNN_STATUS_SUCCESS;

module_load_failed: {
  cudnnStatus_t status = map_driver_error(result);
  free(entry);
  return status;
}
}

static cudnnStatus_t launch_im2col(
    struct im2col_module_cache *cache, CUfunction function,
    const void *params, uint32_t output_elements, cudaStream_t stream) {
  if (!cache || !function || !params || !output_elements)
    return CUDNN_STATUS_BAD_PARAM;
  if (cache->max_threads_per_block < NVK_CUDNN_IM2COL_BLOCK_SIZE)
    return CUDNN_STATUS_NOT_SUPPORTED;
  const uint64_t blocks =
      ((uint64_t)output_elements + NVK_CUDNN_IM2COL_BLOCK_SIZE - 1u) /
      NVK_CUDNN_IM2COL_BLOCK_SIZE;
  if (blocks == 0 || blocks > cache->max_grid_x)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;

  void *arguments[] = {(void *)params};
  return map_driver_error(cuLaunchKernel(
      function, (unsigned int)blocks, 1, 1,
      NVK_CUDNN_IM2COL_BLOCK_SIZE, 1, 1, 0, (CUstream)stream, arguments, NULL));
}

static size_t im2col_storage_bytes(cudnnDataType_t type) {
  return nvk_cudnn_float_storage_bytes(type);
}

static uint32_t im2col_storage_type(cudnnDataType_t type) {
  switch (type) {
  case CUDNN_DATA_FLOAT:
    return NVK_CUDNN_IM2COL_STORAGE_F32;
  case CUDNN_DATA_HALF:
    return NVK_CUDNN_IM2COL_STORAGE_F16;
  case CUDNN_DATA_BFLOAT16:
    return NVK_CUDNN_IM2COL_STORAGE_BF16;
  default:
    return UINT32_MAX;
  }
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnIm2Col(
    cudnnHandle_t handle, const cudnnTensorDescriptor_t x_desc,
    const void *x, const cudnnFilterDescriptor_t w_desc,
    const cudnnConvolutionDescriptor_t conv_desc, void *col_buffer) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = nvk_cudnn_pooling_internal_validate_handle(handle);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (!x_desc || !x || !w_desc || !conv_desc || !col_buffer) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }

  nvk_cudnn_pooling_tensor_view x_view;
  status = nvk_cudnn_pooling_internal_tensor_view(
      (cudnnTensorDescriptor_t)x_desc, &x_view);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (x_view.rank != 4) {
    status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    goto done;
  }
  if (x_view.format != CUDNN_TENSOR_NCHW) {
    status = CUDNN_STATUS_NOT_SUPPORTED_LAYOUT;
    goto done;
  }
  const uint32_t storage_type = im2col_storage_type(x_view.data_type);
  if (storage_type == UINT32_MAX) {
    status = CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
    goto done;
  }

  cudnnDataType_t filter_type = CUDNN_DATA_FLOAT;
  cudnnTensorFormat_t filter_format = CUDNN_TENSOR_NCHW;
  int filter_k = 0, filter_c = 0, filter_h = 0, filter_w = 0;
  status = cudnnGetFilter4dDescriptor(w_desc, &filter_type, &filter_format,
                                      &filter_k, &filter_c, &filter_h,
                                      &filter_w);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (filter_type != x_view.data_type) {
    status = CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
    goto done;
  }
  if (filter_format != CUDNN_TENSOR_NCHW) {
    status = CUDNN_STATUS_NOT_SUPPORTED_LAYOUT;
    goto done;
  }

  int group_count = 0;
  status = cudnnGetConvolutionGroupCount(
      (cudnnConvolutionDescriptor_t)conv_desc, &group_count);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (group_count != 1) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }

  int pad_h = 0, pad_w = 0, stride_h = 0, stride_w = 0;
  int dilation_h = 0, dilation_w = 0;
  cudnnConvolutionMode_t mode = CUDNN_CROSS_CORRELATION;
  cudnnDataType_t compute_type = CUDNN_DATA_FLOAT;
  status = cudnnGetConvolution2dDescriptor(
      (cudnnConvolutionDescriptor_t)conv_desc, &pad_h, &pad_w, &stride_h,
      &stride_w, &dilation_h, &dilation_w, &mode, &compute_type);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (compute_type != CUDNN_DATA_FLOAT) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }
  if (mode != CUDNN_CONVOLUTION && mode != CUDNN_CROSS_CORRELATION) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }

  const int n = x_view.dimensions[0];
  const int c = x_view.dimensions[1];
  const int h = x_view.dimensions[3];
  const int w = x_view.dimensions[4];
  if (filter_c != c) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  int output_n = 0, output_k = 0, output_h = 0, output_w = 0;
  status = cudnnGetConvolution2dForwardOutputDim(conv_desc, x_desc, w_desc,
                                                &output_n, &output_k,
                                                &output_h, &output_w);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (output_n != n || output_k != filter_k) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }

  uint64_t row_count = (uint64_t)(uint32_t)n * (uint32_t)output_h;
  if (output_w <= 0 || filter_h <= 0 || filter_w <= 0 || c <= 0 || n <= 0 ||
      row_count > NVK_CUDNN_IM2COL_MAX_ELEMENTS / (uint32_t)output_w) {
    status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    goto done;
  }
  row_count *= (uint32_t)output_w;
  uint64_t column_width = (uint64_t)(uint32_t)c * (uint32_t)filter_h;
  if (column_width > NVK_CUDNN_IM2COL_MAX_ELEMENTS / (uint32_t)filter_w) {
    status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    goto done;
  }
  column_width *= (uint32_t)filter_w;
  if (column_width == 0 ||
      row_count > NVK_CUDNN_IM2COL_MAX_ELEMENTS / column_width) {
    status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    goto done;
  }
  const uint64_t output_elements = row_count * column_width;
  const size_t element_bytes = im2col_storage_bytes(x_view.data_type);
  if (output_elements == 0 ||
      output_elements > NVK_CUDNN_IM2COL_MAX_ELEMENTS ||
      output_elements > UINT32_MAX || !element_bytes ||
      output_elements > SIZE_MAX / element_bytes) {
    status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    goto done;
  }
  const size_t output_bytes = (size_t)output_elements * element_bytes;

  size_t x_span = 0;
  status = nvk_cudnn_pooling_internal_tensor_span(
      (cudnnTensorDescriptor_t)x_desc, true, &x_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (((uintptr_t)x % element_bytes) != 0 ||
      ((uintptr_t)col_buffer % element_bytes) != 0) {
    status = CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER;
    goto done;
  }
  if (nvk_cudnn_pooling_internal_ranges_overlap(x, x_span, col_buffer,
                                                 output_bytes)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  status = nvk_cudnn_pooling_internal_validate_device_span(x, x_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = nvk_cudnn_pooling_internal_validate_device_span(col_buffer,
                                                            output_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  cudaStream_t stream = NULL;
  status = cudnnGetStream(handle, &stream);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  struct im2col_module_cache *cache = NULL;
  status = ensure_im2col_kernel(&cache);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  nvk_cudnn_im2col_storage_params storage_params = {0};
  storage_params.x = (uint64_t)(uintptr_t)x;
  storage_params.col = (uint64_t)(uintptr_t)col_buffer;
  static const uint32_t kRank4Axes[4] = {0u, 1u, 3u, 4u};
  for (size_t axis = 0; axis < 4u; ++axis) {
    const int stride = x_view.strides[kRank4Axes[axis]];
    if (stride <= 0) {
      status = CUDNN_STATUS_BAD_PARAM;
      goto done;
    }
    storage_params.x_strides[axis] = (uint32_t)stride;
  }
  storage_params.n = (uint32_t)n;
  storage_params.c = (uint32_t)c;
  storage_params.h = (uint32_t)h;
  storage_params.w = (uint32_t)w;
  storage_params.filter_h = (uint32_t)filter_h;
  storage_params.filter_w = (uint32_t)filter_w;
  storage_params.out_h = (uint32_t)output_h;
  storage_params.out_w = (uint32_t)output_w;
  storage_params.stride_h = (uint32_t)stride_h;
  storage_params.stride_w = (uint32_t)stride_w;
  storage_params.dilation_h = (uint32_t)dilation_h;
  storage_params.dilation_w = (uint32_t)dilation_w;
  storage_params.pad_h = pad_h;
  storage_params.pad_w = pad_w;
  storage_params.mode = mode == CUDNN_CONVOLUTION ? 1u : 0u;
  storage_params.output_elements = (uint32_t)output_elements;
  storage_params.storage_type = storage_type;
  if (storage_type == NVK_CUDNN_IM2COL_STORAGE_F32) {
    nvk_cudnn_im2col_f32_params params;
    memcpy(&params, &storage_params, sizeof(params));
    status = launch_im2col(cache, cache->function, &params,
                           (uint32_t)output_elements, stream);
  } else {
    CUfunction function = storage_type == NVK_CUDNN_IM2COL_STORAGE_F16
                              ? cache->function_f16
                              : cache->function_bf16;
    if (!function) {
      status = CUDNN_STATUS_NOT_SUPPORTED_RUNTIME_PREREQUISITE_MISSING;
      goto done;
    }
    status = launch_im2col(cache, function, &storage_params,
                           (uint32_t)output_elements, stream);
  }

done:
  nvk_cudnn_error_record(status, "cudnnIm2Col", NULL);
  return status;
}
