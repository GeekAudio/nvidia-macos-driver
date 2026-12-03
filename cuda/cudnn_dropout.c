#define _DARWIN_C_SOURCE 1
#include "cuda_subset.h"
#include "cudnn_api_lock.h"
#include "include/cudnn.h"
#include "cudnn_error_internal.h"
#include "cudnn_pooling_internal.h"
#include "kernels/cudnn/dropout_f32_abi.h"

#include <dlfcn.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define NVK_CUDNN_DROPOUT_KERNEL_ENV "NVK_CUDNN_DROPOUT_CUBIN"
#define NVK_CUDNN_DROPOUT_FORWARD_NAME "nvk_cudnn_dropout_forward_f32_v1"
#define NVK_CUDNN_DROPOUT_BACKWARD_NAME "nvk_cudnn_dropout_backward_f32_v1"
#define NVK_CUDNN_DROPOUT_BLOCK_SIZE 128u
#define NVK_CUDNN_DROPOUT_MAX_ELEMENTS UINT64_C(0x80000000)

struct cudnnDropoutStruct {
  pthread_t owner;
  bool configured;
  bool has_states;
  bool has_pending_work;
  float dropout;
  void *states;
  size_t state_size;
  uint64_t seed;
  uint64_t counter;
  CUcontext state_context;
  CUstream last_stream;
  CUcontext module_context;
  CUmodule module;
  CUfunction forward_function;
  CUfunction backward_function;
  struct cudnnDropoutStruct *next;
};

static cudnnDropoutDescriptor_t g_dropout_descriptors;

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

static cudnnDropoutDescriptor_t find_dropout_descriptor(
    cudnnDropoutDescriptor_t candidate) {
  for (cudnnDropoutDescriptor_t item = g_dropout_descriptors; item;
       item = item->next) {
    if (item == candidate)
      return item;
  }
  return NULL;
}

static cudnnStatus_t validate_dropout_descriptor(
    cudnnDropoutDescriptor_t candidate,
    cudnnDropoutDescriptor_t *descriptor_out) {
  cudnnStatus_t status = nvk_cudnn_pooling_internal_require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  cudnnDropoutDescriptor_t descriptor = find_dropout_descriptor(candidate);
  if (!descriptor || !pthread_equal(descriptor->owner, pthread_self()))
    return CUDNN_STATUS_BAD_PARAM;
  if (descriptor_out)
    *descriptor_out = descriptor;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t validate_handle_context(cudnnHandle_t handle,
                                             CUstream *stream_out,
                                             CUcontext *context_out) {
  cudnnStatus_t status = nvk_cudnn_pooling_internal_validate_handle(handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  cudaStream_t stream = NULL;
  status = cudnnGetStream(handle, &stream);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  CUcontext context = NULL;
  CUresult result = cuCtxGetCurrent(&context);
  if (result != CUDA_SUCCESS)
    return map_driver_error(result);
  if (!context)
    return CUDNN_STATUS_NOT_INITIALIZED;
  if (stream_out)
    *stream_out = (CUstream)stream;
  if (context_out)
    *context_out = context;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t reject_captured_stream(CUstream stream) {
  CUstreamCaptureStatus capture_status = CU_STREAM_CAPTURE_STATUS_NONE;
  CUresult result = cuStreamIsCapturing(stream, &capture_status);
  if (result == CUDA_ERROR_STREAM_CAPTURE_IMPLICIT ||
      (result == CUDA_SUCCESS &&
       capture_status != CU_STREAM_CAPTURE_STATUS_NONE))
    return CUDNN_STATUS_NOT_SUPPORTED;
  if (result != CUDA_SUCCESS)
    return map_driver_error(result);
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t synchronize_pending_work(
    cudnnDropoutDescriptor_t descriptor) {
  if (!descriptor->has_pending_work)
    return CUDNN_STATUS_SUCCESS;
  if (!descriptor->state_context)
    return CUDNN_STATUS_NOT_INITIALIZED;

  CUcontext current = NULL;
  CUresult result = cuCtxGetCurrent(&current);
  if (result != CUDA_SUCCESS)
    return map_driver_error(result);
  bool pushed = false;
  if (current != descriptor->state_context) {
    result = cuCtxPushCurrent_v2(descriptor->state_context);
    if (result != CUDA_SUCCESS)
      return map_driver_error(result);
    pushed = true;
  }

  const unsigned lock_depth = nvk_cudnn_api_lock_suspend();
  result = cuStreamSynchronize(descriptor->last_stream);
  nvk_cudnn_api_lock_resume(lock_depth);
  CUresult pop_result = CUDA_SUCCESS;
  if (pushed) {
    CUcontext popped = NULL;
    pop_result = cuCtxPopCurrent_v2(&popped);
    if (pop_result == CUDA_SUCCESS && popped != descriptor->state_context)
      pop_result = CUDA_ERROR_INVALID_CONTEXT;
  }
  if (result != CUDA_SUCCESS)
    return map_driver_error(result);
  if (pop_result != CUDA_SUCCESS)
    return map_driver_error(pop_result);
  descriptor->has_pending_work = false;
  return CUDNN_STATUS_SUCCESS;
}

static bool find_dropout_kernel_path(char *path, size_t capacity) {
  const char *override = getenv(NVK_CUDNN_DROPOUT_KERNEL_ENV);
  if (override && *override) {
    int length = snprintf(path, capacity, "%s", override);
    return length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0;
  }

  Dl_info info;
  char library_path[PATH_MAX];
  if (dladdr((const void *)(uintptr_t)cudnnDropoutForward, &info) == 0 ||
      !info.dli_fname || strlen(info.dli_fname) >= sizeof(library_path))
    return false;
  memcpy(library_path, info.dli_fname, strlen(info.dli_fname) + 1u);
  char *slash = strrchr(library_path, '/');
  if (!slash)
    return false;
  *slash = '\0';

  static const char *const candidates[] = {
      "../kernels/cudnn/dropout_f32.sm_86.cubin",
      "../../kernels/cudnn/dropout_f32.sm_86.cubin",
      "../cuda/kernels/cudnn/dropout_f32.sm_86.cubin",
      "kernels/cudnn/dropout_f32.sm_86.cubin",
      "../share/nvk-cuda/kernels/cudnn/dropout_f32.sm_86.cubin"};
  for (size_t index = 0; index < sizeof(candidates) / sizeof(candidates[0]);
       ++index) {
    int length = snprintf(path, capacity, "%s/%s", library_path,
                          candidates[index]);
    if (length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0)
      return true;
  }
  return false;
}

static CUresult load_dropout_function(CUmodule module, const char *entry,
                                      CUfunction *function) {
  CUresult result = cuModuleGetFunction(function, module, entry);
  uint32_t count = 0;
  if (result == CUDA_SUCCESS)
    result = nvkCuFunctionGetParameterCount(*function, &count);
  if (result != CUDA_SUCCESS)
    return result;
  if (count != 1)
    return CUDA_ERROR_INVALID_IMAGE;
  size_t offset = 0;
  size_t bytes = 0;
  result = cuFuncGetParamInfo(*function, 0, &offset, &bytes);
  if (result != CUDA_SUCCESS)
    return result;
  return offset == 0 && bytes == sizeof(nvk_cudnn_dropout_params)
             ? CUDA_SUCCESS
             : CUDA_ERROR_INVALID_IMAGE;
}

static cudnnStatus_t unload_dropout_module(
    cudnnDropoutDescriptor_t descriptor) {
  if (!descriptor->module) {
    descriptor->forward_function = NULL;
    descriptor->backward_function = NULL;
    descriptor->module_context = NULL;
    return CUDNN_STATUS_SUCCESS;
  }

  CUcontext current = NULL;
  CUresult result = cuCtxGetCurrent(&current);
  if (result != CUDA_SUCCESS)
    return map_driver_error(result);
  bool pushed = false;
  if (current != descriptor->module_context) {
    result = cuCtxPushCurrent_v2(descriptor->module_context);
    if (result != CUDA_SUCCESS)
      return map_driver_error(result);
    pushed = true;
  }
  result = cuModuleUnload(descriptor->module);
  CUresult pop_result = CUDA_SUCCESS;
  if (pushed) {
    CUcontext popped = NULL;
    pop_result = cuCtxPopCurrent_v2(&popped);
    if (pop_result == CUDA_SUCCESS && popped != descriptor->module_context)
      pop_result = CUDA_ERROR_INVALID_CONTEXT;
  }
  if (result != CUDA_SUCCESS)
    return map_driver_error(result);
  descriptor->module = NULL;
  descriptor->forward_function = NULL;
  descriptor->backward_function = NULL;
  descriptor->module_context = NULL;
  return map_driver_error(pop_result);
}

static cudnnStatus_t ensure_dropout_kernels(
    cudnnDropoutDescriptor_t descriptor, CUcontext context) {
  if (descriptor->module && descriptor->module_context != context) {
    cudnnStatus_t status = unload_dropout_module(descriptor);
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
  }
  if (descriptor->module)
    return CUDNN_STATUS_SUCCESS;

  char path[PATH_MAX];
  if (!find_dropout_kernel_path(path, sizeof(path)))
    return CUDNN_STATUS_NOT_SUPPORTED;
  CUmodule module = NULL;
  CUfunction forward = NULL;
  CUfunction backward = NULL;
  CUresult result = cuModuleLoad(&module, path);
  if (result == CUDA_SUCCESS)
    result = load_dropout_function(module, NVK_CUDNN_DROPOUT_FORWARD_NAME,
                                   &forward);
  if (result == CUDA_SUCCESS)
    result = load_dropout_function(module, NVK_CUDNN_DROPOUT_BACKWARD_NAME,
                                   &backward);
  if (result != CUDA_SUCCESS) {
    if (module)
      (void)cuModuleUnload(module);
    return result == CUDA_ERROR_NOT_FOUND ? CUDNN_STATUS_NOT_SUPPORTED
                                           : map_driver_error(result);
  }
  descriptor->module = module;
  descriptor->module_context = context;
  descriptor->forward_function = forward;
  descriptor->backward_function = backward;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t tensor_layout(cudnnTensorDescriptor_t descriptor,
                                   uint32_t dimensions[5],
                                   uint32_t strides[5], uint32_t *rank_out,
                                   uint32_t *count_out, size_t *span_bytes) {
  nvk_cudnn_pooling_tensor_view view;
  cudnnStatus_t status =
      nvk_cudnn_pooling_internal_tensor_view(descriptor, &view);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (view.rank != 4 && view.rank != 5)
    return CUDNN_STATUS_NOT_SUPPORTED;
  if (view.data_type != CUDNN_DATA_FLOAT)
    return CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;

  const int source_axes[5] = {0, 1, 2, 3, 4};
  const int rank4_axes[4] = {0, 1, 3, 4};
  const uint32_t rank = (uint32_t)view.rank;
  uint64_t count = 1;
  for (uint32_t axis = 0; axis < rank; ++axis) {
    const int source_axis = view.rank == 4 ? rank4_axes[axis]
                                            : source_axes[axis];
    const int dimension = view.dimensions[source_axis];
    const int stride = view.strides[source_axis];
    if (dimension <= 0 || stride < 0 ||
        (uint64_t)dimension > NVK_CUDNN_DROPOUT_MAX_ELEMENTS / count ||
        (uint64_t)stride > UINT32_MAX)
      return CUDNN_STATUS_NOT_SUPPORTED;
    dimensions[axis] = (uint32_t)dimension;
    strides[axis] = (uint32_t)stride;
    count *= (uint64_t)dimension;
  }
  if (count > NVK_CUDNN_DROPOUT_MAX_ELEMENTS || count > UINT32_MAX)
    return CUDNN_STATUS_NOT_SUPPORTED;

  status = nvk_cudnn_pooling_internal_tensor_span(descriptor, true, span_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  *rank_out = rank;
  *count_out = (uint32_t)count;
  return CUDNN_STATUS_SUCCESS;
}

static bool layouts_match(uint32_t rank_a, const uint32_t dimensions_a[5],
                          uint32_t rank_b, const uint32_t dimensions_b[5]) {
  if (rank_a != rank_b)
    return false;
  for (uint32_t axis = 0; axis < rank_a; ++axis) {
    if (dimensions_a[axis] != dimensions_b[axis])
      return false;
  }
  return true;
}

static bool strides_match(uint32_t rank, const uint32_t left[5],
                          const uint32_t right[5]) {
  for (uint32_t axis = 0; axis < rank; ++axis) {
    if (left[axis] != right[axis])
      return false;
  }
  return true;
}

static cudnnStatus_t validate_tensor_pair(
    cudnnTensorDescriptor_t input_desc, const void *input,
    cudnnTensorDescriptor_t output_desc, void *output,
    uint32_t dimensions[5], uint32_t input_strides[5],
    uint32_t output_strides[5], uint32_t *rank_out, uint32_t *count_out,
    size_t *input_span_out, size_t *output_span_out) {
  if (!input || !output)
    return CUDNN_STATUS_BAD_PARAM;

  uint32_t input_dimensions[5] = {0};
  uint32_t output_dimensions[5] = {0};
  uint32_t input_rank = 0;
  uint32_t output_rank = 0;
  uint32_t input_count = 0;
  uint32_t output_count = 0;
  cudnnStatus_t status = tensor_layout(input_desc, input_dimensions,
                                       input_strides, &input_rank,
                                       &input_count, input_span_out);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = tensor_layout(output_desc, output_dimensions, output_strides,
                         &output_rank, &output_count, output_span_out);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (!layouts_match(input_rank, input_dimensions, output_rank,
                     output_dimensions) || input_count != output_count)
    return CUDNN_STATUS_BAD_PARAM;
  memcpy(dimensions, input_dimensions, sizeof(input_dimensions));
  if (input == output &&
      !strides_match(input_rank, input_strides, output_strides))
    return CUDNN_STATUS_BAD_PARAM;
  if (((uintptr_t)input % sizeof(float)) != 0 ||
      ((uintptr_t)output % sizeof(float)) != 0)
    return CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER;
  if (input != output &&
      nvk_cudnn_pooling_internal_ranges_overlap(input, *input_span_out,
                                                output, *output_span_out))
    return CUDNN_STATUS_BAD_PARAM;
  status = nvk_cudnn_pooling_internal_validate_device_span(input,
                                                            *input_span_out);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = nvk_cudnn_pooling_internal_validate_device_span(output,
                                                            *output_span_out);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  *rank_out = input_rank;
  *count_out = input_count;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t validate_dropout_storage(
    cudnnDropoutDescriptor_t descriptor, const void *input,
    size_t input_span, const void *output, size_t output_span,
    const void *reserve_space, size_t reserve_space_size,
    size_t required_reserve_size, CUcontext context) {
  if (!descriptor->configured || !descriptor->has_states ||
      !descriptor->states)
    return CUDNN_STATUS_BAD_PARAM;
  if (descriptor->state_context != context)
    return CUDNN_STATUS_NOT_INITIALIZED;
  if (((uintptr_t)descriptor->states %
       _Alignof(nvk_cudnn_dropout_state)) != 0 ||
      ((uintptr_t)reserve_space %
       _Alignof(nvk_cudnn_dropout_reserve_header)) != 0)
    return CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER;
  if (!reserve_space || reserve_space_size < required_reserve_size)
    return CUDNN_STATUS_BAD_PARAM;

  cudnnStatus_t status = nvk_cudnn_pooling_internal_validate_device_span(
      descriptor->states, descriptor->state_size);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = nvk_cudnn_pooling_internal_validate_device_span(reserve_space,
                                                            reserve_space_size);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;

  if (nvk_cudnn_pooling_internal_ranges_overlap(
          descriptor->states, descriptor->state_size, input, input_span) ||
      nvk_cudnn_pooling_internal_ranges_overlap(
          descriptor->states, descriptor->state_size, output, output_span) ||
      nvk_cudnn_pooling_internal_ranges_overlap(
          descriptor->states, descriptor->state_size, reserve_space,
          reserve_space_size) ||
      nvk_cudnn_pooling_internal_ranges_overlap(reserve_space,
                                                reserve_space_size, input,
                                                input_span) ||
      nvk_cudnn_pooling_internal_ranges_overlap(reserve_space,
                                                reserve_space_size, output,
                                                output_span))
    return CUDNN_STATUS_BAD_PARAM;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t launch_dropout_kernel(CUfunction function,
                                          const nvk_cudnn_dropout_params *params,
                                          uint32_t count, CUstream stream) {
  CUdevice device = 0;
  CUresult result = cuCtxGetDevice(&device);
  int max_grid_x = 0;
  int max_threads = 0;
  if (result == CUDA_SUCCESS)
    result = cuDeviceGetAttribute(&max_grid_x,
                                  CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, device);
  if (result == CUDA_SUCCESS)
    result = cuDeviceGetAttribute(&max_threads,
                                  CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                                  device);
  if (result != CUDA_SUCCESS)
    return map_driver_error(result);

  const uint64_t blocks =
      ((uint64_t)count + NVK_CUDNN_DROPOUT_BLOCK_SIZE - 1u) /
      NVK_CUDNN_DROPOUT_BLOCK_SIZE;
  if (max_grid_x <= 0 || blocks > (uint32_t)max_grid_x ||
      max_threads < (int)NVK_CUDNN_DROPOUT_BLOCK_SIZE)
    return CUDNN_STATUS_NOT_SUPPORTED;
  int function_threads = 0;
  result = cuFuncGetAttribute(&function_threads,
                              CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                              function);
  if (result == CUDA_SUCCESS &&
      function_threads < (int)NVK_CUDNN_DROPOUT_BLOCK_SIZE)
    return CUDNN_STATUS_NOT_SUPPORTED;
  if (result != CUDA_SUCCESS && result != CUDA_ERROR_NOT_SUPPORTED)
    return map_driver_error(result);

  void *kernel_params[] = {(void *)params};
  result = cuLaunchKernel(function, (unsigned int)blocks, 1, 1,
                          NVK_CUDNN_DROPOUT_BLOCK_SIZE, 1, 1, 0, stream,
                          kernel_params, NULL);
  return map_driver_error(result);
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnCreateDropoutDescriptor(
    cudnnDropoutDescriptor_t *descriptor_out) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = nvk_cudnn_pooling_internal_require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (!descriptor_out) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  *descriptor_out = NULL;
  cudnnDropoutDescriptor_t descriptor = calloc(1, sizeof(*descriptor));
  if (!descriptor) {
    status = CUDNN_STATUS_ALLOC_FAILED;
    goto done;
  }
  descriptor->owner = pthread_self();
  descriptor->next = g_dropout_descriptors;
  g_dropout_descriptors = descriptor;
  *descriptor_out = descriptor;

done:
  nvk_cudnn_error_record(status, "cudnnCreateDropoutDescriptor", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnDestroyDropoutDescriptor(
    cudnnDropoutDescriptor_t candidate) {
  NVK_CUDNN_API_GUARD();
  cudnnDropoutDescriptor_t descriptor = NULL;
  cudnnStatus_t status = validate_dropout_descriptor(candidate, &descriptor);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = synchronize_pending_work(descriptor);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = unload_dropout_module(descriptor);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  cudnnDropoutDescriptor_t *link = &g_dropout_descriptors;
  while (*link && *link != descriptor)
    link = &(*link)->next;
  if (*link)
    *link = descriptor->next;
  free(descriptor);

done:
  nvk_cudnn_error_record(status, "cudnnDestroyDropoutDescriptor", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSetDropoutDescriptor(
    cudnnDropoutDescriptor_t candidate, cudnnHandle_t handle, float dropout,
    void *states, size_t state_size_in_bytes, unsigned long long seed) {
  NVK_CUDNN_API_GUARD();
  cudnnDropoutDescriptor_t descriptor = NULL;
  CUstream stream = NULL;
  CUcontext context = NULL;
  cudnnStatus_t status = validate_dropout_descriptor(candidate, &descriptor);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = validate_handle_context(handle, &stream, &context);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = reject_captured_stream(stream);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (!isfinite(dropout) || dropout < 0.0f || dropout >= 1.0f) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  if (states) {
    if (state_size_in_bytes < NVK_CUDNN_DROPOUT_STATE_BYTES) {
      status = CUDNN_STATUS_INVALID_VALUE;
      goto done;
    }
    if ((uintptr_t)states % _Alignof(nvk_cudnn_dropout_state) != 0) {
      status = CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER;
      goto done;
    }
    status = nvk_cudnn_pooling_internal_validate_device_span(
        states, state_size_in_bytes);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  status = synchronize_pending_work(descriptor);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  if (states) {
    const nvk_cudnn_dropout_state initial_state = {
        NVK_CUDNN_DROPOUT_STATE_MAGIC, (uint64_t)seed, 0,
        NVK_CUDNN_DROPOUT_STATE_VERSION};
    CUresult result = cuMemcpyHtoD_v2((CUdeviceptr)(uintptr_t)states,
                                      &initial_state, sizeof(initial_state));
    if (result != CUDA_SUCCESS) {
      status = map_driver_error(result);
      goto done;
    }
  }

  descriptor->configured = true;
  descriptor->dropout = dropout;
  if (states) {
    descriptor->has_states = true;
    descriptor->states = states;
    descriptor->state_size = state_size_in_bytes;
    descriptor->seed = (uint64_t)seed;
    descriptor->counter = 0;
    descriptor->state_context = context;
    descriptor->last_stream = stream;
    descriptor->has_pending_work = false;
  }

done:
  nvk_cudnn_error_record(status, "cudnnSetDropoutDescriptor", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetDropoutDescriptor(
    cudnnDropoutDescriptor_t candidate, cudnnHandle_t handle, float *dropout,
    void **states, unsigned long long *seed) {
  NVK_CUDNN_API_GUARD();
  cudnnDropoutDescriptor_t descriptor = NULL;
  CUcontext context = NULL;
  cudnnStatus_t status = validate_dropout_descriptor(candidate, &descriptor);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = validate_handle_context(handle, NULL, &context);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (!dropout || !states || !seed || !descriptor->configured) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  if (descriptor->state_context && descriptor->state_context != context) {
    status = CUDNN_STATUS_NOT_INITIALIZED;
    goto done;
  }
  *dropout = descriptor->dropout;
  *states = descriptor->states;
  *seed = (unsigned long long)descriptor->seed;

done:
  nvk_cudnn_error_record(status, "cudnnGetDropoutDescriptor", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnRestoreDropoutDescriptor(
    cudnnDropoutDescriptor_t candidate, cudnnHandle_t handle, float dropout,
    void *states, size_t state_size_in_bytes, unsigned long long seed) {
  NVK_CUDNN_API_GUARD();
  cudnnDropoutDescriptor_t descriptor = NULL;
  CUstream stream = NULL;
  CUcontext context = NULL;
  cudnnStatus_t status = validate_dropout_descriptor(candidate, &descriptor);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = validate_handle_context(handle, &stream, &context);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = reject_captured_stream(stream);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (!isfinite(dropout) || dropout < 0.0f || dropout >= 1.0f || !states) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  if (state_size_in_bytes < NVK_CUDNN_DROPOUT_STATE_BYTES) {
    status = CUDNN_STATUS_INVALID_VALUE;
    goto done;
  }
  if ((uintptr_t)states % _Alignof(nvk_cudnn_dropout_state) != 0) {
    status = CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER;
    goto done;
  }
  status = nvk_cudnn_pooling_internal_validate_device_span(
      states, state_size_in_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = synchronize_pending_work(descriptor);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  nvk_cudnn_dropout_state saved_state = {0};
  CUresult result = cuMemcpyDtoH_v2(
      &saved_state, (CUdeviceptr)(uintptr_t)states, sizeof(saved_state));
  if (result != CUDA_SUCCESS) {
    status = map_driver_error(result);
    goto done;
  }
  if (saved_state.magic != NVK_CUDNN_DROPOUT_STATE_MAGIC ||
      saved_state.version != NVK_CUDNN_DROPOUT_STATE_VERSION) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }

  descriptor->configured = true;
  descriptor->has_states = true;
  descriptor->dropout = dropout;
  descriptor->states = states;
  descriptor->state_size = state_size_in_bytes;
  descriptor->seed = saved_state.seed;
  descriptor->counter = saved_state.counter;
  descriptor->state_context = context;
  descriptor->last_stream = stream;
  descriptor->has_pending_work = false;
  (void)seed; /* cuDNN restore preserves the seed saved in the state buffer. */

done:
  nvk_cudnn_error_record(status, "cudnnRestoreDropoutDescriptor", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnDropoutGetStatesSize(
    cudnnHandle_t handle, size_t *size_in_bytes) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status =
      nvk_cudnn_pooling_internal_validate_handle(handle);
  if (status == CUDNN_STATUS_SUCCESS) {
    if (!size_in_bytes)
      status = CUDNN_STATUS_BAD_PARAM;
    else
      *size_in_bytes = NVK_CUDNN_DROPOUT_STATE_BYTES;
  }
  nvk_cudnn_error_record(status, "cudnnDropoutGetStatesSize", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnDropoutGetReserveSpaceSize(
    cudnnTensorDescriptor_t x_desc, size_t *size_in_bytes) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = nvk_cudnn_pooling_internal_require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (!size_in_bytes) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  uint32_t dimensions[5] = {0};
  uint32_t strides[5] = {0};
  uint32_t rank = 0;
  uint32_t count = 0;
  size_t span_bytes = 0;
  status = tensor_layout(x_desc, dimensions, strides, &rank, &count,
                         &span_bytes);
  if (status == CUDNN_STATUS_SUCCESS) {
    if ((size_t)count > SIZE_MAX - NVK_CUDNN_DROPOUT_RESERVE_HEADER_BYTES)
      status = CUDNN_STATUS_NOT_SUPPORTED;
    else
      *size_in_bytes = NVK_CUDNN_DROPOUT_RESERVE_HEADER_BYTES + (size_t)count;
  }

done:
  nvk_cudnn_error_record(status, "cudnnDropoutGetReserveSpaceSize", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnDropoutForward(
    cudnnHandle_t handle, const cudnnDropoutDescriptor_t dropout_candidate,
    const cudnnTensorDescriptor_t x_desc, const void *x,
    const cudnnTensorDescriptor_t y_desc, void *y, void *reserve_space,
    size_t reserve_space_size_in_bytes) {
  NVK_CUDNN_API_GUARD();
  cudnnDropoutDescriptor_t descriptor = NULL;
  CUstream stream = NULL;
  CUcontext context = NULL;
  cudnnStatus_t status =
      validate_dropout_descriptor((cudnnDropoutDescriptor_t)dropout_candidate,
                                  &descriptor);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = validate_handle_context(handle, &stream, &context);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = reject_captured_stream(stream);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  uint32_t dimensions[5] = {0};
  uint32_t input_strides[5] = {0};
  uint32_t output_strides[5] = {0};
  uint32_t rank = 0;
  uint32_t count = 0;
  size_t input_span = 0;
  size_t output_span = 0;
  status = validate_tensor_pair((cudnnTensorDescriptor_t)x_desc, x,
                                (cudnnTensorDescriptor_t)y_desc, y,
                                dimensions, input_strides, output_strides,
                                &rank, &count, &input_span, &output_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if ((size_t)count > SIZE_MAX - NVK_CUDNN_DROPOUT_RESERVE_HEADER_BYTES) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }
  const size_t required_reserve_size =
      NVK_CUDNN_DROPOUT_RESERVE_HEADER_BYTES + (size_t)count;
  status = validate_dropout_storage(descriptor, x, input_span, y, output_span,
                                    reserve_space,
                                    reserve_space_size_in_bytes,
                                    required_reserve_size, context);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (UINT64_MAX - descriptor->counter < count) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }
  if (descriptor->has_pending_work && descriptor->last_stream != stream) {
    status = synchronize_pending_work(descriptor);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  status = ensure_dropout_kernels(descriptor, context);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  nvk_cudnn_dropout_params params = {0};
  params.x = (uint64_t)(uintptr_t)x;
  params.y = (uint64_t)(uintptr_t)y;
  params.states = (uint64_t)(uintptr_t)descriptor->states;
  params.reserve_space = (uint64_t)(uintptr_t)reserve_space;
  params.seed = descriptor->seed;
  params.counter = descriptor->counter;
  memcpy(params.dimensions, dimensions, sizeof(dimensions));
  memcpy(params.x_strides, input_strides, sizeof(input_strides));
  memcpy(params.y_strides, output_strides, sizeof(output_strides));
  params.count = count;
  params.rank = rank;
  params.mode = 0;
  params.dropout = descriptor->dropout;
  params.scale = descriptor->dropout == 0.0f
                     ? 1.0f
                     : 1.0f / (1.0f - descriptor->dropout);
  status = launch_dropout_kernel(descriptor->forward_function, &params, count,
                                 stream);
  if (status == CUDNN_STATUS_SUCCESS) {
    descriptor->counter += count;
    descriptor->last_stream = stream;
    descriptor->has_pending_work = true;
  }

done:
  nvk_cudnn_error_record(status, "cudnnDropoutForward", NULL);
  return status;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnDropoutBackward(
    cudnnHandle_t handle, const cudnnDropoutDescriptor_t dropout_candidate,
    const cudnnTensorDescriptor_t dy_desc, const void *dy,
    const cudnnTensorDescriptor_t dx_desc, void *dx, void *reserve_space,
    size_t reserve_space_size_in_bytes) {
  NVK_CUDNN_API_GUARD();
  cudnnDropoutDescriptor_t descriptor = NULL;
  CUstream stream = NULL;
  CUcontext context = NULL;
  cudnnStatus_t status =
      validate_dropout_descriptor((cudnnDropoutDescriptor_t)dropout_candidate,
                                  &descriptor);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = validate_handle_context(handle, &stream, &context);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = reject_captured_stream(stream);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  uint32_t dimensions[5] = {0};
  uint32_t input_strides[5] = {0};
  uint32_t output_strides[5] = {0};
  uint32_t rank = 0;
  uint32_t count = 0;
  size_t input_span = 0;
  size_t output_span = 0;
  status = validate_tensor_pair((cudnnTensorDescriptor_t)dy_desc, dy,
                                (cudnnTensorDescriptor_t)dx_desc, dx,
                                dimensions, input_strides, output_strides,
                                &rank, &count, &input_span, &output_span);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if ((size_t)count > SIZE_MAX - NVK_CUDNN_DROPOUT_RESERVE_HEADER_BYTES) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }
  const size_t required_reserve_size =
      NVK_CUDNN_DROPOUT_RESERVE_HEADER_BYTES + (size_t)count;
  status = validate_dropout_storage(descriptor, dy, input_span, dx,
                                    output_span, reserve_space,
                                    reserve_space_size_in_bytes,
                                    required_reserve_size, context);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (descriptor->has_pending_work && descriptor->last_stream != stream) {
    status = synchronize_pending_work(descriptor);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  status = ensure_dropout_kernels(descriptor, context);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  nvk_cudnn_dropout_params params = {0};
  params.x = (uint64_t)(uintptr_t)dy;
  params.y = (uint64_t)(uintptr_t)dx;
  params.reserve_space = (uint64_t)(uintptr_t)reserve_space;
  memcpy(params.dimensions, dimensions, sizeof(dimensions));
  memcpy(params.x_strides, input_strides, sizeof(input_strides));
  memcpy(params.y_strides, output_strides, sizeof(output_strides));
  params.count = count;
  params.rank = rank;
  params.mode = 1;
  status = launch_dropout_kernel(descriptor->backward_function, &params, count,
                                 stream);
  if (status == CUDNN_STATUS_SUCCESS) {
    descriptor->last_stream = stream;
    descriptor->has_pending_work = true;
  }

done:
  nvk_cudnn_error_record(status, "cudnnDropoutBackward", NULL);
  return status;
}
