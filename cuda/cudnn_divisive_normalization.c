#define _DARWIN_C_SOURCE 1
#include "cuda_subset.h"
#include "cudnn_api_lock.h"
#include "cudnn_error_internal.h"
#include "cudnn_pooling_internal.h"
#include "kernels/cudnn/divnorm_f32_abi.h"

#include <dlfcn.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define DIVNORM_KERNEL_ENV "NVK_CUDNN_DIVNORM_CUBIN"
#define DIVNORM_RESIDUAL_NAME "nvk_cudnn_divnorm_residual_f32_v1"
#define DIVNORM_VARIANCE_NAME "nvk_cudnn_divnorm_variance_f32_v1"
#define DIVNORM_FORWARD_NAME "nvk_cudnn_divnorm_forward_f32_v1"
#define DIVNORM_BACKWARD_NAME "nvk_cudnn_divnorm_backward_f32_v1"

struct divnorm_module_cache {
  CUcontext context;
  unsigned long long context_id;
  CUmodule module;
  CUfunction residual;
  CUfunction variance;
  CUfunction forward;
  CUfunction backward;
  uint32_t max_grid_x;
  struct divnorm_module_cache *next;
};

struct divnorm_tensor {
  nvk_cudnn_pooling_tensor_view view;
  size_t span_bytes;
};

static struct divnorm_module_cache *g_divnorm_modules;

static cudnnStatus_t divnorm_map_driver_error(CUresult result) {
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

static cudnnStatus_t divnorm_validate_tensor(cudnnTensorDescriptor_t candidate,
                                             struct divnorm_tensor *tensor) {
  if (!tensor)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  memset(tensor, 0, sizeof(*tensor));
  cudnnStatus_t status =
      nvk_cudnn_pooling_internal_tensor_view(candidate, &tensor->view);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (tensor->view.rank != 4 && tensor->view.rank != 5)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  if (tensor->view.data_type != CUDNN_DATA_FLOAT)
    return CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
  if (tensor->view.format != CUDNN_TENSOR_NCHW)
    return CUDNN_STATUS_NOT_SUPPORTED_LAYOUT;
  for (size_t axis = 0; axis < 5; ++axis) {
    if (tensor->view.dimensions[axis] <= 0)
      return CUDNN_STATUS_BAD_PARAM;
    if (tensor->view.dimensions[axis] > 1 && tensor->view.strides[axis] <= 0)
      return CUDNN_STATUS_BAD_PARAM;
  }
  if (tensor->view.rank == 4 && tensor->view.dimensions[2] != 1)
    return CUDNN_STATUS_BAD_PARAM;
  return nvk_cudnn_pooling_internal_tensor_span(
      candidate, true, &tensor->span_bytes);
}

static bool divnorm_same_shape(const struct divnorm_tensor *left,
                               const struct divnorm_tensor *right) {
  if (left->view.rank != right->view.rank ||
      left->view.data_type != right->view.data_type)
    return false;
  for (size_t axis = 0; axis < 5; ++axis)
    if (left->view.dimensions[axis] != right->view.dimensions[axis])
      return false;
  return true;
}

static bool divnorm_same_strides(const struct divnorm_tensor *left,
                                 const struct divnorm_tensor *right) {
  for (size_t axis = 0; axis < 5; ++axis)
    if (left->view.strides[axis] != right->view.strides[axis])
      return false;
  return true;
}

static cudnnStatus_t divnorm_validate_pointer(const void *pointer, size_t span,
                                             bool optional) {
  if (!pointer)
    return optional ? CUDNN_STATUS_SUCCESS : CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  if (((uintptr_t)pointer & (sizeof(float) - 1u)) != 0)
    return CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER;
  return nvk_cudnn_pooling_internal_validate_device_span(pointer, span);
}

static bool divnorm_find_kernel_path(char *path, size_t capacity) {
  const char *override = getenv(DIVNORM_KERNEL_ENV);
  if (override && *override) {
    int length = snprintf(path, capacity, "%s", override);
    return length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0;
  }

  Dl_info info;
  if (dladdr((const void *)(uintptr_t)cudnnDivisiveNormalizationForward,
             &info) == 0 ||
      !info.dli_fname || strlen(info.dli_fname) >= PATH_MAX)
    return false;
  char library_path[PATH_MAX];
  memcpy(library_path, info.dli_fname, strlen(info.dli_fname) + 1u);
  char *slash = strrchr(library_path, '/');
  if (!slash)
    return false;
  *slash = '\0';

  static const char *const candidates[] = {
      "../kernels/cudnn/divnorm_f32.sm_86.cubin",
      "../../kernels/cudnn/divnorm_f32.sm_86.cubin",
      "../cuda/kernels/cudnn/divnorm_f32.sm_86.cubin",
      "kernels/cudnn/divnorm_f32.sm_86.cubin",
      "../share/nvk-cuda/kernels/cudnn/divnorm_f32.sm_86.cubin"};
  for (size_t index = 0; index < sizeof(candidates) / sizeof(candidates[0]);
       ++index) {
    int length = snprintf(path, capacity, "%s/%s", library_path,
                          candidates[index]);
    if (length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0)
      return true;
  }
  return false;
}

static bool divnorm_function_abi_matches(CUfunction function) {
  uint32_t parameter_count = 0;
  size_t parameter_offset = 0;
  size_t parameter_size = 0;
  CUresult result = nvkCuFunctionGetParameterCount(function, &parameter_count);
  if (result == CUDA_SUCCESS && parameter_count == 1)
    result = cuFuncGetParamInfo(function, 0, &parameter_offset, &parameter_size);
  return result == CUDA_SUCCESS && parameter_count == 1 &&
         parameter_offset == 0 &&
         parameter_size == sizeof(nvk_cudnn_divnorm_params);
}

static void divnorm_discard_destroyed_contexts(void) {
  struct divnorm_module_cache **link = &g_divnorm_modules;
  while (*link) {
    struct divnorm_module_cache *entry = *link;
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

static cudnnStatus_t divnorm_ensure_kernel(
    struct divnorm_module_cache **cache_out) {
  if (!cache_out)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  *cache_out = NULL;

  CUcontext context = NULL;
  CUresult result = cuCtxGetCurrent(&context);
  if (result != CUDA_SUCCESS)
    return divnorm_map_driver_error(result);
  if (!context)
    return CUDNN_STATUS_NOT_INITIALIZED;
  unsigned long long context_id = 0;
  result = cuCtxGetId(context, &context_id);
  if (result != CUDA_SUCCESS)
    return divnorm_map_driver_error(result);

  divnorm_discard_destroyed_contexts();
  for (struct divnorm_module_cache *entry = g_divnorm_modules; entry;
       entry = entry->next) {
    if (entry->context == context && entry->context_id == context_id) {
      *cache_out = entry;
      return CUDNN_STATUS_SUCCESS;
    }
  }

  CUdevice device = 0;
  result = cuCtxGetDevice(&device);
  if (result != CUDA_SUCCESS)
    return divnorm_map_driver_error(result);
  int max_grid_x = 0;
  result = cuDeviceGetAttribute(&max_grid_x,
                                CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, device);
  if (result != CUDA_SUCCESS)
    return divnorm_map_driver_error(result);
  if (max_grid_x <= 0)
    return CUDNN_STATUS_NOT_SUPPORTED;

  char path[PATH_MAX];
  if (!divnorm_find_kernel_path(path, sizeof(path)))
    return CUDNN_STATUS_NOT_SUPPORTED;
  struct divnorm_module_cache *entry = calloc(1, sizeof(*entry));
  if (!entry)
    return CUDNN_STATUS_INTERNAL_ERROR_HOST_ALLOCATION_FAILED;
  result = cuModuleLoad(&entry->module, path);
  if (result != CUDA_SUCCESS)
    goto module_load_failed;
  result = cuModuleGetFunction(&entry->residual, entry->module,
                               DIVNORM_RESIDUAL_NAME);
  if (result == CUDA_SUCCESS)
    result = cuModuleGetFunction(&entry->variance, entry->module,
                                 DIVNORM_VARIANCE_NAME);
  if (result == CUDA_SUCCESS)
    result = cuModuleGetFunction(&entry->forward, entry->module,
                                 DIVNORM_FORWARD_NAME);
  if (result == CUDA_SUCCESS)
    result = cuModuleGetFunction(&entry->backward, entry->module,
                                 DIVNORM_BACKWARD_NAME);
  if (result != CUDA_SUCCESS ||
      !divnorm_function_abi_matches(entry->residual) ||
      !divnorm_function_abi_matches(entry->variance) ||
      !divnorm_function_abi_matches(entry->forward) ||
      !divnorm_function_abi_matches(entry->backward)) {
    if (result == CUDA_SUCCESS)
      result = CUDA_ERROR_INVALID_IMAGE;
    (void)cuModuleUnload(entry->module);
    goto module_load_failed;
  }

  entry->context = context;
  entry->context_id = context_id;
  entry->max_grid_x = (uint32_t)max_grid_x;
  entry->next = g_divnorm_modules;
  g_divnorm_modules = entry;
  *cache_out = entry;
  return CUDNN_STATUS_SUCCESS;

module_load_failed: {
  cudnnStatus_t status = divnorm_map_driver_error(result);
  free(entry);
  return status;
}
}

static cudnnStatus_t divnorm_launch_one(struct divnorm_module_cache *cache,
                                        CUfunction function,
                                        const nvk_cudnn_divnorm_params *params,
                                        uint64_t count, cudaStream_t stream) {
  if (!cache || !function || !params || count == 0 ||
      count > NVK_CUDNN_DIVNORM_MAX_ELEMENTS)
    return CUDNN_STATUS_BAD_PARAM;
  const uint64_t blocks =
      (count + NVK_CUDNN_DIVNORM_BLOCK_SIZE - 1u) /
      NVK_CUDNN_DIVNORM_BLOCK_SIZE;
  if (blocks == 0 || blocks > cache->max_grid_x)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  void *arguments[] = {(void *)params};
  return divnorm_map_driver_error(cuLaunchKernel(
      function, (unsigned int)blocks, 1, 1, NVK_CUDNN_DIVNORM_BLOCK_SIZE, 1,
      1, 0, (CUstream)stream, arguments, NULL));
}

static cudnnStatus_t divnorm_launch_pipeline(
    struct divnorm_module_cache *cache,
    const nvk_cudnn_divnorm_params *params, uint64_t count,
    cudaStream_t stream, bool backward) {
  cudnnStatus_t status = divnorm_launch_one(cache, cache->residual, params,
                                            count, stream);
  if (status == CUDNN_STATUS_SUCCESS)
    status = divnorm_launch_one(cache, cache->variance, params, count, stream);
  if (status == CUDNN_STATUS_SUCCESS)
    status = divnorm_launch_one(cache,
                                backward ? cache->backward : cache->forward,
                                params, count, stream);
  return status;
}

static cudnnStatus_t divnorm_count_elements(
    const nvk_cudnn_pooling_tensor_view *view, uint64_t *count) {
  if (!view || !count)
    return CUDNN_STATUS_BAD_PARAM;
  uint64_t total = 1;
  for (size_t axis = 0; axis < 5; ++axis) {
    const uint64_t dimension = (uint32_t)view->dimensions[axis];
    if (dimension == 0 || total > NVK_CUDNN_DIVNORM_MAX_ELEMENTS / dimension)
      return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    total *= dimension;
  }
  *count = total;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t divnorm_read_scale(const void *pointer, float *value) {
  if (!pointer || !value)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  memcpy(value, pointer, sizeof(*value));
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t divnorm_read_descriptor(cudnnLRNDescriptor_t norm_desc,
                                             unsigned *window,
                                             float *lrn_alpha,
                                             float *lrn_beta, float *lrn_k) {
  double alpha = 0.0, beta = 0.0, k = 0.0;
  cudnnStatus_t status = cudnnGetLRNDescriptor(norm_desc, window, &alpha,
                                              &beta, &k);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (!isfinite(alpha) || !isfinite(beta) || !isfinite(k) || alpha < 0.0 ||
      beta <= 0.0 || k <= 0.0)
    return CUDNN_STATUS_BAD_PARAM;
  *lrn_alpha = (float)alpha;
  *lrn_beta = (float)beta;
  *lrn_k = (float)k;
  return CUDNN_STATUS_SUCCESS;
}

static void divnorm_copy_strides(uint32_t dest[5],
                                 const nvk_cudnn_pooling_tensor_view *view) {
  for (size_t axis = 0; axis < 5; ++axis)
    dest[axis] = (uint32_t)view->strides[axis];
}

static cudnnStatus_t divnorm_validate_scratch(
    void *temp, void *temp2, size_t span, const void *const *other_pointers,
    const size_t *other_spans, size_t other_count) {
  cudnnStatus_t status = divnorm_validate_pointer(temp, span, false);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = divnorm_validate_pointer(temp2, span, false);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (nvk_cudnn_pooling_internal_ranges_overlap(temp, span, temp2, span))
    return CUDNN_STATUS_BAD_PARAM;
  for (size_t index = 0; index < other_count; ++index) {
    if (!other_pointers[index])
      continue;
    if (nvk_cudnn_pooling_internal_ranges_overlap(
            temp, span, other_pointers[index], other_spans[index]) ||
        nvk_cudnn_pooling_internal_ranges_overlap(
            temp2, span, other_pointers[index], other_spans[index]))
      return CUDNN_STATUS_BAD_PARAM;
  }
  return CUDNN_STATUS_SUCCESS;
}

static void divnorm_fill_params(nvk_cudnn_divnorm_params *params,
                                const struct divnorm_tensor *x,
                                const struct divnorm_tensor *y,
                                const struct divnorm_tensor *dy,
                                const struct divnorm_tensor *dx,
                                const void *x_pointer,
                                const void *means_pointer, void *temp_pointer,
                                void *temp2_pointer, void *y_pointer,
                                const void *dy_pointer, void *dx_pointer,
                                void *d_means_pointer, unsigned window,
                                float output_alpha, float output_beta,
                                float lrn_alpha, float lrn_beta, float lrn_k) {
  memset(params, 0, sizeof(*params));
  params->x = (uint64_t)(uintptr_t)x_pointer;
  params->means = (uint64_t)(uintptr_t)means_pointer;
  params->temp = (uint64_t)(uintptr_t)temp_pointer;
  params->temp2 = (uint64_t)(uintptr_t)temp2_pointer;
  params->y = (uint64_t)(uintptr_t)y_pointer;
  params->dy = (uint64_t)(uintptr_t)dy_pointer;
  params->dx = (uint64_t)(uintptr_t)dx_pointer;
  params->d_means = (uint64_t)(uintptr_t)d_means_pointer;
  for (size_t axis = 0; axis < 5; ++axis)
    params->dimensions[axis] = (uint32_t)x->view.dimensions[axis];
  divnorm_copy_strides(params->x_strides, &x->view);
  divnorm_copy_strides(params->y_strides, y ? &y->view : &x->view);
  if (dy)
    divnorm_copy_strides(params->dy_strides, &dy->view);
  if (dx)
    divnorm_copy_strides(params->dx_strides, &dx->view);
  params->rank = (uint32_t)x->view.rank;
  params->window = window;
  params->spatial_rank = x->view.rank == 5 ? 3u : 2u;
  uint32_t window_volume = 1;
  for (uint32_t axis = 0; axis < params->spatial_rank; ++axis)
    window_volume *= window;
  params->output_alpha = output_alpha;
  params->output_beta = output_beta;
  params->variance_scale = lrn_alpha / (float)window_volume;
  params->lrn_beta = lrn_beta;
  params->lrn_k = lrn_k;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnDivisiveNormalizationForward(
    cudnnHandle_t handle, cudnnLRNDescriptor_t norm_desc,
    cudnnDivNormMode_t mode, const void *alpha_pointer,
    const cudnnTensorDescriptor_t x_candidate, const void *x_pointer,
    const void *means_pointer, void *temp_pointer, void *temp2_pointer,
    const void *beta_pointer, const cudnnTensorDescriptor_t y_candidate,
    void *y_pointer) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = nvk_cudnn_pooling_internal_require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = nvk_cudnn_pooling_internal_validate_handle(handle);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (mode != CUDNN_DIVNORM_PRECOMPUTED_MEANS) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }

  float output_alpha = 0.0f, output_beta = 0.0f;
  status = divnorm_read_scale(alpha_pointer, &output_alpha);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = divnorm_read_scale(beta_pointer, &output_beta);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  struct divnorm_tensor x, y;
  status = divnorm_validate_tensor((cudnnTensorDescriptor_t)x_candidate, &x);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = divnorm_validate_tensor((cudnnTensorDescriptor_t)y_candidate, &y);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (!divnorm_same_shape(&x, &y)) {
    status = CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    goto done;
  }
  if (!divnorm_same_strides(&x, &y)) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }

  status = divnorm_validate_pointer(x_pointer, x.span_bytes, false);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = divnorm_validate_pointer(means_pointer, x.span_bytes, true);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = divnorm_validate_pointer(y_pointer, y.span_bytes, false);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  const void *scratch_exclusions[] = {x_pointer, means_pointer, y_pointer};
  const size_t scratch_spans[] = {x.span_bytes, x.span_bytes, y.span_bytes};
  status = divnorm_validate_scratch(temp_pointer, temp2_pointer, x.span_bytes,
                                    scratch_exclusions, scratch_spans, 3);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  unsigned window = 0;
  float lrn_alpha = 0.0f, lrn_beta = 0.0f, lrn_k = 0.0f;
  status = divnorm_read_descriptor(norm_desc, &window, &lrn_alpha, &lrn_beta,
                                   &lrn_k);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  uint64_t count = 0;
  status = divnorm_count_elements(&x.view, &count);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  nvk_cudnn_divnorm_params params;
  divnorm_fill_params(&params, &x, &y, NULL, NULL, x_pointer, means_pointer,
                      temp_pointer, temp2_pointer, y_pointer, NULL, NULL, NULL,
                      window, output_alpha, output_beta, lrn_alpha, lrn_beta,
                      lrn_k);
  struct divnorm_module_cache *cache = NULL;
  status = divnorm_ensure_kernel(&cache);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  cudaStream_t stream = NULL;
  status = cudnnGetStream(handle, &stream);
  if (status == CUDNN_STATUS_SUCCESS)
    status = divnorm_launch_pipeline(cache, &params, count, stream, false);
done:
  nvk_cudnn_error_record(status, "cudnnDivisiveNormalizationForward", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnDivisiveNormalizationBackward(
    cudnnHandle_t handle, cudnnLRNDescriptor_t norm_desc,
    cudnnDivNormMode_t mode, const void *alpha_pointer,
    const cudnnTensorDescriptor_t x_candidate, const void *x_pointer,
    const void *means_pointer, const void *dy_pointer, void *temp_pointer,
    void *temp2_pointer, const void *beta_pointer,
    const cudnnTensorDescriptor_t dx_means_candidate, void *dx_pointer,
    void *d_means_pointer) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = nvk_cudnn_pooling_internal_require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = nvk_cudnn_pooling_internal_validate_handle(handle);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (mode != CUDNN_DIVNORM_PRECOMPUTED_MEANS) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }

  float output_alpha = 0.0f, output_beta = 0.0f;
  status = divnorm_read_scale(alpha_pointer, &output_alpha);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = divnorm_read_scale(beta_pointer, &output_beta);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  struct divnorm_tensor x, dy, dx;
  status = divnorm_validate_tensor((cudnnTensorDescriptor_t)x_candidate, &x);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = divnorm_validate_tensor((cudnnTensorDescriptor_t)x_candidate, &dy);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = divnorm_validate_tensor((cudnnTensorDescriptor_t)dx_means_candidate,
                                   &dx);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (!divnorm_same_shape(&x, &dy) || !divnorm_same_shape(&x, &dx)) {
    status = CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    goto done;
  }
  if (!divnorm_same_strides(&x, &dy) || !divnorm_same_strides(&x, &dx)) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }

  status = divnorm_validate_pointer(x_pointer, x.span_bytes, false);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = divnorm_validate_pointer(means_pointer, x.span_bytes, true);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = divnorm_validate_pointer(dy_pointer, dy.span_bytes, false);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = divnorm_validate_pointer(dx_pointer, dx.span_bytes, false);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = divnorm_validate_pointer(d_means_pointer, dx.span_bytes, true);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (d_means_pointer &&
      nvk_cudnn_pooling_internal_ranges_overlap(
          dx_pointer, dx.span_bytes, d_means_pointer, dx.span_bytes)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  if (nvk_cudnn_pooling_internal_ranges_overlap(
          dx_pointer, dx.span_bytes, dy_pointer, dy.span_bytes) ||
      (d_means_pointer &&
       nvk_cudnn_pooling_internal_ranges_overlap(
           d_means_pointer, dx.span_bytes, dy_pointer, dy.span_bytes))) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  const void *scratch_exclusions[] = {x_pointer, means_pointer, dy_pointer,
                                      dx_pointer, d_means_pointer};
  const size_t scratch_spans[] = {x.span_bytes, x.span_bytes, dy.span_bytes,
                                  dx.span_bytes, dx.span_bytes};
  status = divnorm_validate_scratch(temp_pointer, temp2_pointer, x.span_bytes,
                                    scratch_exclusions, scratch_spans, 5);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  unsigned window = 0;
  float lrn_alpha = 0.0f, lrn_beta = 0.0f, lrn_k = 0.0f;
  status = divnorm_read_descriptor(norm_desc, &window, &lrn_alpha, &lrn_beta,
                                   &lrn_k);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  uint64_t count = 0;
  status = divnorm_count_elements(&x.view, &count);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  nvk_cudnn_divnorm_params params;
  divnorm_fill_params(&params, &x, NULL, &dy, &dx, x_pointer, means_pointer,
                      temp_pointer, temp2_pointer, NULL, dy_pointer, dx_pointer,
                      d_means_pointer, window, output_alpha, output_beta,
                      lrn_alpha, lrn_beta, lrn_k);
  struct divnorm_module_cache *cache = NULL;
  status = divnorm_ensure_kernel(&cache);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  cudaStream_t stream = NULL;
  status = cudnnGetStream(handle, &stream);
  if (status == CUDNN_STATUS_SUCCESS)
    status = divnorm_launch_pipeline(cache, &params, count, stream, true);
done:
  nvk_cudnn_error_record(status, "cudnnDivisiveNormalizationBackward", NULL);
  return status;
}
