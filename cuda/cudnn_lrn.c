#define _DARWIN_C_SOURCE 1
#include "cuda_subset.h"
#include "cudnn_api_lock.h"
#include "cudnn_error_internal.h"
#include "cudnn_pooling_internal.h"
#include "kernels/cudnn/lrn_f32_abi.h"

#include <dlfcn.h>
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define LRN_KERNEL_ENV "NVK_CUDNN_LRN_CUBIN"
#define LRN_KERNEL_NAME "nvk_cudnn_lrn_f32"
#define LRN_MAX_ELEMENTS UINT64_C(0x80000000)

struct cudnnLRNStruct {
  unsigned window;
  double alpha;
  double beta;
  double k;
  struct cudnnLRNStruct *next;
};

struct lrn_module_cache {
  CUcontext context;
  unsigned long long context_id;
  CUmodule module;
  CUfunction function;
  uint32_t max_grid_x;
  struct lrn_module_cache *next;
};

struct lrn_tensor {
  nvk_cudnn_pooling_tensor_view view;
  uint32_t dimensions[4];
  uint32_t strides[4];
  size_t span_bytes;
};

static cudnnLRNDescriptor_t g_lrn_descriptors;
static struct lrn_module_cache *g_lrn_modules;

static cudnnLRNDescriptor_t find_lrn(cudnnLRNDescriptor_t candidate) {
  for (cudnnLRNDescriptor_t item = g_lrn_descriptors; item; item = item->next)
    if (item == candidate)
      return item;
  return NULL;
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

static cudnnStatus_t validate_lrn_tensor(cudnnTensorDescriptor_t candidate,
                                          bool output,
                                          struct lrn_tensor *tensor) {
  if (!tensor)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  memset(tensor, 0, sizeof(*tensor));
  cudnnStatus_t status = nvk_cudnn_pooling_internal_tensor_view(
      candidate, &tensor->view);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (tensor->view.rank != 4)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  if (tensor->view.data_type != CUDNN_DATA_FLOAT)
    return CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
  if (tensor->view.format != CUDNN_TENSOR_NCHW &&
      tensor->view.format != CUDNN_TENSOR_NHWC)
    return CUDNN_STATUS_NOT_SUPPORTED_LAYOUT;

  /* Tensor descriptors are exposed in canonical NCHW order; rank-4 views
   * carry their spatial extents and strides in slots 3 and 4. */
  const int dims[4] = {tensor->view.dimensions[0],
                       tensor->view.dimensions[1],
                       tensor->view.dimensions[3],
                       tensor->view.dimensions[4]};
  const int strides[4] = {tensor->view.strides[0],
                          tensor->view.strides[1],
                          tensor->view.strides[3],
                          tensor->view.strides[4]};
  uint64_t elements = 1;
  for (size_t axis = 0; axis < 4; ++axis) {
    if (dims[axis] <= 0 || strides[axis] <= 0)
      return CUDNN_STATUS_BAD_PARAM;
    if (elements > LRN_MAX_ELEMENTS / (uint64_t)dims[axis])
      return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    elements *= (uint64_t)dims[axis];
    tensor->dimensions[axis] = (uint32_t)dims[axis];
    tensor->strides[axis] = (uint32_t)strides[axis];
  }
  return nvk_cudnn_pooling_internal_tensor_span(
      candidate, output, &tensor->span_bytes);
}

static bool lrn_dimensions_equal(const struct lrn_tensor *left,
                                 const struct lrn_tensor *right) {
  for (size_t axis = 0; axis < 4; ++axis)
    if (left->dimensions[axis] != right->dimensions[axis])
      return false;
  return true;
}

static cudnnStatus_t validate_lrn_pointer(const void *pointer, size_t span) {
  if (!pointer)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  if (((uintptr_t)pointer & (sizeof(float) - 1u)) != 0)
    return CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER;
  return nvk_cudnn_pooling_internal_validate_device_span(pointer, span);
}

static bool find_lrn_kernel_path(char *path, size_t capacity) {
  const char *override = getenv(LRN_KERNEL_ENV);
  if (override && *override) {
    int length = snprintf(path, capacity, "%s", override);
    return length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0;
  }

  Dl_info info;
  char library_path[PATH_MAX];
  if (dladdr((const void *)(uintptr_t)cudnnLRNCrossChannelForward, &info) == 0 ||
      !info.dli_fname || strlen(info.dli_fname) >= sizeof(library_path))
    return false;
  memcpy(library_path, info.dli_fname, strlen(info.dli_fname) + 1u);
  char *slash = strrchr(library_path, '/');
  if (!slash)
    return false;
  *slash = '\0';

  static const char *const candidates[] = {
      "../kernels/cudnn/lrn_f32.sm_86.cubin",
      "../../kernels/cudnn/lrn_f32.sm_86.cubin",
      "../cuda/kernels/cudnn/lrn_f32.sm_86.cubin",
      "kernels/cudnn/lrn_f32.sm_86.cubin",
      "../share/nvk-cuda/kernels/cudnn/lrn_f32.sm_86.cubin"};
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
  struct lrn_module_cache **link = &g_lrn_modules;
  while (*link) {
    struct lrn_module_cache *entry = *link;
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

static cudnnStatus_t ensure_lrn_kernel(struct lrn_module_cache **cache_out) {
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
  for (struct lrn_module_cache *entry = g_lrn_modules; entry;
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
  result = cuDeviceGetAttribute(&max_grid_x,
                                CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, device);
  if (result != CUDA_SUCCESS)
    return map_driver_error(result);
  if (max_grid_x <= 0)
    return CUDNN_STATUS_NOT_SUPPORTED;

  char path[PATH_MAX];
  if (!find_lrn_kernel_path(path, sizeof(path)))
    return CUDNN_STATUS_NOT_SUPPORTED;
  struct lrn_module_cache *entry = calloc(1, sizeof(*entry));
  if (!entry)
    return CUDNN_STATUS_INTERNAL_ERROR_HOST_ALLOCATION_FAILED;
  result = cuModuleLoad(&entry->module, path);
  if (result != CUDA_SUCCESS)
    goto module_load_failed;
  result = cuModuleGetFunction(&entry->function, entry->module,
                               LRN_KERNEL_NAME);
  if (result != CUDA_SUCCESS) {
    (void)cuModuleUnload(entry->module);
    goto module_load_failed;
  }
  uint32_t parameter_count = 0;
  size_t parameter_offset = 0, parameter_size = 0;
  result = nvkCuFunctionGetParameterCount(entry->function, &parameter_count);
  if (result == CUDA_SUCCESS && parameter_count == 1)
    result = cuFuncGetParamInfo(entry->function, 0, &parameter_offset,
                                &parameter_size);
  if (result != CUDA_SUCCESS || parameter_count != 1 || parameter_offset != 0 ||
      parameter_size != sizeof(nvk_cudnn_lrn_params)) {
    if (result == CUDA_SUCCESS)
      result = CUDA_ERROR_INVALID_IMAGE;
    (void)cuModuleUnload(entry->module);
    goto module_load_failed;
  }

  entry->context = context;
  entry->context_id = context_id;
  entry->max_grid_x = (uint32_t)max_grid_x;
  entry->next = g_lrn_modules;
  g_lrn_modules = entry;
  *cache_out = entry;
  return CUDNN_STATUS_SUCCESS;

module_load_failed: {
  cudnnStatus_t status = map_driver_error(result);
  free(entry);
  return status;
}
}

static cudnnStatus_t launch_lrn(struct lrn_module_cache *cache,
                               const nvk_cudnn_lrn_params *params,
                               cudaStream_t stream) {
  const uint64_t count = (uint64_t)params->dimensions[0] *
                         params->dimensions[1] * params->dimensions[2] *
                         params->dimensions[3];
  if (!cache || !cache->function || !params || count == 0 ||
      count > LRN_MAX_ELEMENTS)
    return CUDNN_STATUS_BAD_PARAM;
  const uint64_t blocks = (count + NVK_CUDNN_LRN_BLOCK_SIZE - 1u) /
                          NVK_CUDNN_LRN_BLOCK_SIZE;
  if (blocks == 0 || blocks > cache->max_grid_x)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  void *arguments[] = {(void *)params};
  return map_driver_error(cuLaunchKernel(
      cache->function, (unsigned int)blocks, 1, 1, NVK_CUDNN_LRN_BLOCK_SIZE,
      1, 1, 0, (CUstream)stream, arguments, NULL));
}

static cudnnStatus_t read_scaling_factor(const void *pointer, float *value) {
  if (!pointer || !value)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  memcpy(value, pointer, sizeof(*value));
  return CUDNN_STATUS_SUCCESS;
}

static void fill_params(nvk_cudnn_lrn_params *params,
                        const struct lrn_tensor *x,
                        const struct lrn_tensor *y,
                        const struct lrn_tensor *dy,
                        const struct lrn_tensor *dx,
                        const cudnnLRNDescriptor_t norm, uint32_t direction,
                        float alpha, float beta) {
  memset(params, 0, sizeof(*params));
  params->dimensions[0] = x->dimensions[0];
  params->dimensions[1] = x->dimensions[1];
  params->dimensions[2] = x->dimensions[2];
  params->dimensions[3] = x->dimensions[3];
  memcpy(params->x_strides, x->strides, sizeof(params->x_strides));
  memcpy(params->y_strides, y->strides, sizeof(params->y_strides));
  if (dy)
    memcpy(params->dy_strides, dy->strides, sizeof(params->dy_strides));
  if (dx)
    memcpy(params->dx_strides, dx->strides, sizeof(params->dx_strides));
  params->window = norm->window;
  params->direction = direction;
  params->alpha = alpha;
  params->beta = beta;
  params->lrn_alpha = (float)norm->alpha;
  params->lrn_beta = (float)norm->beta;
  params->lrn_k = (float)norm->k;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnCreateLRNDescriptor(cudnnLRNDescriptor_t *norm_desc) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = nvk_cudnn_pooling_internal_require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (!norm_desc) {
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    goto done;
  }
  *norm_desc = NULL;
  cudnnLRNDescriptor_t desc = calloc(1, sizeof(*desc));
  if (!desc) {
    status = CUDNN_STATUS_ALLOC_FAILED;
    goto done;
  }
  desc->window = 5;
  desc->alpha = 1.0e-4;
  desc->beta = 0.75;
  desc->k = 2.0;
  desc->next = g_lrn_descriptors;
  g_lrn_descriptors = desc;
  *norm_desc = desc;
  status = CUDNN_STATUS_SUCCESS;
done:
  nvk_cudnn_error_record(status, "cudnnCreateLRNDescriptor", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnSetLRNDescriptor(cudnnLRNDescriptor_t candidate, unsigned lrn_n,
                      double lrn_alpha, double lrn_beta, double lrn_k) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = nvk_cudnn_pooling_internal_require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  cudnnLRNDescriptor_t desc = find_lrn(candidate);
  if (!desc || lrn_n < CUDNN_LRN_MIN_N || lrn_n > CUDNN_LRN_MAX_N ||
      !isfinite(lrn_alpha) || lrn_alpha < CUDNN_LRN_MIN_K ||
      !isfinite(lrn_beta) || lrn_beta < CUDNN_LRN_MIN_BETA ||
      !isfinite(lrn_k) || lrn_k < CUDNN_LRN_MIN_K) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  desc->window = lrn_n;
  desc->alpha = lrn_alpha;
  desc->beta = lrn_beta;
  desc->k = lrn_k;
  status = CUDNN_STATUS_SUCCESS;
done:
  nvk_cudnn_error_record(status, "cudnnSetLRNDescriptor", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetLRNDescriptor(cudnnLRNDescriptor_t candidate, unsigned *lrn_n,
                      double *lrn_alpha, double *lrn_beta, double *lrn_k) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = nvk_cudnn_pooling_internal_require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  cudnnLRNDescriptor_t desc = find_lrn(candidate);
  if (!desc) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  if (lrn_n)
    *lrn_n = desc->window;
  if (lrn_alpha)
    *lrn_alpha = desc->alpha;
  if (lrn_beta)
    *lrn_beta = desc->beta;
  if (lrn_k)
    *lrn_k = desc->k;
  status = CUDNN_STATUS_SUCCESS;
done:
  nvk_cudnn_error_record(status, "cudnnGetLRNDescriptor", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnDestroyLRNDescriptor(cudnnLRNDescriptor_t candidate) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = nvk_cudnn_pooling_internal_require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  cudnnLRNDescriptor_t desc = find_lrn(candidate);
  if (!desc) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  cudnnLRNDescriptor_t *link = &g_lrn_descriptors;
  while (*link && *link != desc)
    link = &(*link)->next;
  *link = desc->next;
  free(desc);
  status = CUDNN_STATUS_SUCCESS;
done:
  nvk_cudnn_error_record(status, "cudnnDestroyLRNDescriptor", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnLRNCrossChannelForward(cudnnHandle_t handle,
                            cudnnLRNDescriptor_t norm_candidate,
                            cudnnLRNMode_t lrn_mode, const void *alpha_pointer,
                            const cudnnTensorDescriptor_t x_candidate,
                            const void *x_pointer, const void *beta_pointer,
                            const cudnnTensorDescriptor_t y_candidate,
                            void *y_pointer) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = nvk_cudnn_pooling_internal_require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = nvk_cudnn_pooling_internal_validate_handle(handle);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  cudnnLRNDescriptor_t norm = find_lrn(norm_candidate);
  if (!norm || lrn_mode != CUDNN_LRN_CROSS_CHANNEL_DIM1) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }

  float alpha = 0.0f, beta = 0.0f;
  status = read_scaling_factor(alpha_pointer, &alpha);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = read_scaling_factor(beta_pointer, &beta);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  struct lrn_tensor x, y;
  status = validate_lrn_tensor((cudnnTensorDescriptor_t)x_candidate, false, &x);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = validate_lrn_tensor((cudnnTensorDescriptor_t)y_candidate, true, &y);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (!lrn_dimensions_equal(&x, &y)) {
    status = CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    goto done;
  }
  status = validate_lrn_pointer(x_pointer, x.span_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = validate_lrn_pointer(y_pointer, y.span_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (nvk_cudnn_pooling_internal_ranges_overlap(
          x_pointer, x.span_bytes, y_pointer, y.span_bytes)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }

  nvk_cudnn_lrn_params params;
  fill_params(&params, &x, &y, NULL, NULL, norm, NVK_CUDNN_LRN_FORWARD,
              alpha, beta);
  params.x = (uint64_t)(uintptr_t)x_pointer;
  params.y = (uint64_t)(uintptr_t)y_pointer;
  struct lrn_module_cache *cache = NULL;
  status = ensure_lrn_kernel(&cache);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  cudaStream_t stream = NULL;
  status = cudnnGetStream(handle, &stream);
  if (status == CUDNN_STATUS_SUCCESS)
    status = launch_lrn(cache, &params, stream);
done:
  nvk_cudnn_error_record(status, "cudnnLRNCrossChannelForward", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnLRNCrossChannelBackward(
    cudnnHandle_t handle, cudnnLRNDescriptor_t norm_candidate,
    cudnnLRNMode_t lrn_mode, const void *alpha_pointer,
    const cudnnTensorDescriptor_t y_candidate, const void *y_pointer,
    const cudnnTensorDescriptor_t dy_candidate, const void *dy_pointer,
    const cudnnTensorDescriptor_t x_candidate, const void *x_pointer,
    const void *beta_pointer, const cudnnTensorDescriptor_t dx_candidate,
    void *dx_pointer) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = nvk_cudnn_pooling_internal_require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = nvk_cudnn_pooling_internal_validate_handle(handle);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  cudnnLRNDescriptor_t norm = find_lrn(norm_candidate);
  if (!norm || lrn_mode != CUDNN_LRN_CROSS_CHANNEL_DIM1) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }

  float alpha = 0.0f, beta = 0.0f;
  status = read_scaling_factor(alpha_pointer, &alpha);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = read_scaling_factor(beta_pointer, &beta);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  struct lrn_tensor y, dy, x, dx;
  status = validate_lrn_tensor((cudnnTensorDescriptor_t)y_candidate, false, &y);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = validate_lrn_tensor((cudnnTensorDescriptor_t)dy_candidate, false, &dy);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = validate_lrn_tensor((cudnnTensorDescriptor_t)x_candidate, false, &x);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = validate_lrn_tensor((cudnnTensorDescriptor_t)dx_candidate, true, &dx);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (!lrn_dimensions_equal(&y, &x) || !lrn_dimensions_equal(&dy, &x) ||
      !lrn_dimensions_equal(&dx, &x)) {
    status = CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    goto done;
  }
  status = validate_lrn_pointer(y_pointer, y.span_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = validate_lrn_pointer(dy_pointer, dy.span_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = validate_lrn_pointer(x_pointer, x.span_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = validate_lrn_pointer(dx_pointer, dx.span_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (nvk_cudnn_pooling_internal_ranges_overlap(
          dx_pointer, dx.span_bytes, x_pointer, x.span_bytes) ||
      nvk_cudnn_pooling_internal_ranges_overlap(
          dx_pointer, dx.span_bytes, y_pointer, y.span_bytes) ||
      nvk_cudnn_pooling_internal_ranges_overlap(
          dx_pointer, dx.span_bytes, dy_pointer, dy.span_bytes)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }

  nvk_cudnn_lrn_params params;
  fill_params(&params, &x, &y, &dy, &dx, norm, NVK_CUDNN_LRN_BACKWARD,
              alpha, beta);
  params.x = (uint64_t)(uintptr_t)x_pointer;
  params.y = (uint64_t)(uintptr_t)y_pointer;
  params.dy = (uint64_t)(uintptr_t)dy_pointer;
  params.dx = (uint64_t)(uintptr_t)dx_pointer;
  struct lrn_module_cache *cache = NULL;
  status = ensure_lrn_kernel(&cache);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  cudaStream_t stream = NULL;
  status = cudnnGetStream(handle, &stream);
  if (status == CUDNN_STATUS_SUCCESS)
    status = launch_lrn(cache, &params, stream);
done:
  nvk_cudnn_error_record(status, "cudnnLRNCrossChannelBackward", NULL);
  return status;
}
