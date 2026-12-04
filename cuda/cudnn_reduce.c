#define _DARWIN_C_SOURCE 1
#include "cuda_subset.h"
#include "cudnn_api_lock.h"
#include "cudnn_error_internal.h"
#include "cudnn_pooling_internal.h"
#include "cudnn_reduce_internal.h"
#include "include/cudnn.h"
#include "kernels/cudnn/reduce_f32_abi.h"

#include <dlfcn.h>
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define CUDNN_REDUCE_CUBIN_ENV "NVK_CUDNN_REDUCE_CUBIN"
#define CUDNN_REDUCE_MAX_ELEMENTS UINT64_C(0x80000000)
#define CUDNN_REDUCE_KERNEL_NAME "nvk_cudnn_reduce_f32_v3"
#define CUDNN_REDUCE_CONTEXT_SLOTS 4

struct cudnnReduceTensorStruct {
  cudnnReduceTensorOp_t operation;
  cudnnDataType_t compute_type;
  cudnnNanPropagation_t nan_propagation;
  cudnnReduceTensorIndices_t indices;
  cudnnIndicesType_t indices_type;
  bool configured;
  struct cudnnReduceTensorStruct *next;
};

typedef struct cudnn_reduce_kernel_slot {
  CUcontext context;
  CUmodule module;
  CUfunction function;
} cudnn_reduce_kernel_slot;

typedef struct cudnn_reduce_problem {
  nvk_cudnn_pooling_tensor_view input;
  nvk_cudnn_pooling_tensor_view output;
  size_t input_span;
  size_t output_span;
  uint64_t output_elements;
  uint64_t reduction_elements;
  uint32_t reduction_dimensions[NVK_CUDNN_REDUCE_RANK];
} cudnn_reduce_problem;

static cudnnReduceTensorDescriptor_t g_reduce_descriptors;
static cudnn_reduce_kernel_slot g_reduce_kernels[CUDNN_REDUCE_CONTEXT_SLOTS];

static cudnnReduceTensorDescriptor_t
find_reduce_descriptor(cudnnReduceTensorDescriptor_t candidate) {
  for (cudnnReduceTensorDescriptor_t item = g_reduce_descriptors; item;
       item = item->next)
    if (item == candidate)
      return item;
  return NULL;
}

static cudnnStatus_t reduce_record(cudnnStatus_t status, const char *name) {
  nvk_cudnn_error_record(status, name, NULL);
  return status;
}

static bool reduce_operation_valid(cudnnReduceTensorOp_t operation) {
  return operation >= CUDNN_REDUCE_TENSOR_ADD &&
         operation <= CUDNN_REDUCE_TENSOR_MUL_NO_ZEROS;
}

static bool reduce_indices_type_valid(cudnnIndicesType_t type) {
  return type == CUDNN_16BIT_INDICES || type == CUDNN_32BIT_INDICES ||
         type == CUDNN_64BIT_INDICES || type == CUDNN_8BIT_INDICES;
}

static bool reduce_tensor_type_valid(cudnnDataType_t type) {
  return type == CUDNN_DATA_FLOAT || type == CUDNN_DATA_HALF;
}

static uint32_t reduce_storage_type_code(cudnnDataType_t type) {
  if (type == CUDNN_DATA_HALF)
    return NVK_CUDNN_REDUCE_TYPE_F16;
  if (type == CUDNN_DATA_BFLOAT16)
    return NVK_CUDNN_REDUCE_TYPE_BF16;
  return NVK_CUDNN_REDUCE_TYPE_F32;
}

static cudnnStatus_t reduce_validate_tensor(
    cudnnTensorDescriptor_t descriptor, bool output,
    nvk_cudnn_pooling_tensor_view *view, size_t *span) {
  cudnnStatus_t status =
      nvk_cudnn_pooling_internal_tensor_view(descriptor, view);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (view->rank < 4 || view->rank > 5)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  if (!reduce_tensor_type_valid(view->data_type))
    return CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
  if (view->format != CUDNN_TENSOR_NCHW &&
      view->format != CUDNN_TENSOR_NHWC)
    return CUDNN_STATUS_NOT_SUPPORTED_LAYOUT;
  for (size_t axis = 0; axis < NVK_CUDNN_REDUCE_RANK; ++axis) {
    if (view->dimensions[axis] <= 0 || view->strides[axis] < 0)
      return CUDNN_STATUS_BAD_PARAM;
  }
  return nvk_cudnn_pooling_internal_tensor_span(descriptor, output, span);
}

static cudnnStatus_t reduce_problem_init(
    cudnnReduceTensorDescriptor_t reduce_desc,
    cudnnTensorDescriptor_t input_desc, cudnnTensorDescriptor_t output_desc,
    cudnn_reduce_problem *problem) {
  if (!reduce_desc || !reduce_desc->configured || !problem)
    return CUDNN_STATUS_BAD_PARAM;
  cudnnStatus_t status = reduce_validate_tensor(
      input_desc, false, &problem->input, &problem->input_span);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = reduce_validate_tensor(output_desc, true, &problem->output,
                                  &problem->output_span);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (problem->input.rank != problem->output.rank)
    return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;

  uint64_t output_elements = 1;
  uint64_t reduction_elements = 1;
  bool has_reduced_axis = false;
  for (size_t axis = 0; axis < NVK_CUDNN_REDUCE_RANK; ++axis) {
    const uint32_t input_extent = (uint32_t)problem->input.dimensions[axis];
    const uint32_t output_extent = (uint32_t)problem->output.dimensions[axis];
    if (output_extent != input_extent && output_extent != 1)
      return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    if (output_elements > CUDNN_REDUCE_MAX_ELEMENTS / output_extent)
      return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    output_elements *= output_extent;
    problem->reduction_dimensions[axis] =
        output_extent == 1 && input_extent > 1 ? input_extent : 1;
    if (problem->reduction_dimensions[axis] > 1) {
      has_reduced_axis = true;
      if (reduction_elements >
          CUDNN_REDUCE_MAX_ELEMENTS / problem->reduction_dimensions[axis])
        return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
      reduction_elements *= problem->reduction_dimensions[axis];
    }
  }
  if (!has_reduced_axis)
    return CUDNN_STATUS_BAD_PARAM;
  problem->output_elements = output_elements;
  problem->reduction_elements = reduction_elements;
  return CUDNN_STATUS_SUCCESS;
}

static bool reduce_kernel_path(char *path, size_t capacity) {
  static const char *const candidates[] = {
      "../kernels/cudnn/reduce_f32.sm_86.cubin",
      "../../kernels/cudnn/reduce_f32.sm_86.cubin",
      "../cuda/kernels/cudnn/reduce_f32.sm_86.cubin",
      "kernels/cudnn/reduce_f32.sm_86.cubin",
      "../share/nvk-cuda/kernels/cudnn/reduce_f32.sm_86.cubin"};
  const char *override = getenv(CUDNN_REDUCE_CUBIN_ENV);
  if (override && *override) {
    if (strlen(override) < capacity && access(override, R_OK) == 0 &&
        snprintf(path, capacity, "%s", override) > 0)
      return true;
    return false;
  }

  Dl_info info;
  char library_path[PATH_MAX];
  if (dladdr((const void *)(uintptr_t)cudnnCreateReduceTensorDescriptor,
             &info) == 0 ||
      !info.dli_fname || strlen(info.dli_fname) >= sizeof(library_path))
    return false;
  memcpy(library_path, info.dli_fname, strlen(info.dli_fname) + 1);
  char *slash = strrchr(library_path, '/');
  if (!slash)
    return false;
  *slash = '\0';
  for (size_t index = 0; index < sizeof(candidates) / sizeof(candidates[0]);
       ++index) {
    const int length =
        snprintf(path, capacity, "%s/%s", library_path, candidates[index]);
    if (length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0)
      return true;
  }
  return false;
}

static cudnnStatus_t reduce_kernel_for_current_context(CUfunction *function) {
  if (!function)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  CUcontext context = NULL;
  CUresult result = cuCtxGetCurrent(&context);
  if (result != CUDA_SUCCESS || !context)
    return CUDNN_STATUS_NOT_INITIALIZED;
  for (size_t index = 0; index < CUDNN_REDUCE_CONTEXT_SLOTS; ++index) {
    if (g_reduce_kernels[index].context == context) {
      *function = g_reduce_kernels[index].function;
      return CUDNN_STATUS_SUCCESS;
    }
  }

  size_t slot = CUDNN_REDUCE_CONTEXT_SLOTS;
  for (size_t index = 0; index < CUDNN_REDUCE_CONTEXT_SLOTS; ++index)
    if (!g_reduce_kernels[index].context) {
      slot = index;
      break;
    }
  if (slot == CUDNN_REDUCE_CONTEXT_SLOTS)
    return CUDNN_STATUS_NOT_SUPPORTED;

  char path[PATH_MAX];
  if (!reduce_kernel_path(path, sizeof(path)))
    return CUDNN_STATUS_NOT_SUPPORTED;
  CUmodule module = NULL;
  result = cuModuleLoad(&module, path);
  if (result != CUDA_SUCCESS)
    return CUDNN_STATUS_EXECUTION_FAILED_CUDA_DRIVER;
  CUfunction loaded = NULL;
  result = cuModuleGetFunction(&loaded, module, CUDNN_REDUCE_KERNEL_NAME);
  uint32_t parameter_count = 0;
  if (result == CUDA_SUCCESS)
    result = nvkCuFunctionGetParameterCount(loaded, &parameter_count);
  size_t parameter_offset = 0;
  size_t parameter_size = 0;
  if (result == CUDA_SUCCESS && parameter_count == 1)
    result = cuFuncGetParamInfo(loaded, 0, &parameter_offset, &parameter_size);
  if (result != CUDA_SUCCESS || parameter_count != 1 || parameter_offset != 0 ||
      parameter_size != sizeof(nvk_cudnn_reduce_f32_params)) {
    (void)cuModuleUnload(module);
    return CUDNN_STATUS_NOT_SUPPORTED;
  }
  g_reduce_kernels[slot].context = context;
  g_reduce_kernels[slot].module = module;
  g_reduce_kernels[slot].function = loaded;
  *function = loaded;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t reduce_validate_device_pointer(const void *pointer,
                                                    size_t span,
                                                    size_t alignment) {
  if (!pointer)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  if (!alignment || ((uintptr_t)pointer % alignment) != 0)
    return CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER;
  return nvk_cudnn_pooling_internal_validate_device_span(pointer, span);
}

static cudnnStatus_t reduce_launch_params(
    cudnnHandle_t handle, const nvk_cudnn_reduce_f32_params *params) {
  if (!params || params->output_elements == 0 ||
      params->output_elements > CUDNN_REDUCE_MAX_ELEMENTS)
    return CUDNN_STATUS_BAD_PARAM;
  CUfunction function = NULL;
  cudnnStatus_t status = reduce_kernel_for_current_context(&function);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  cudaStream_t stream = NULL;
  status = cudnnGetStream(handle, &stream);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  const unsigned int grid = (unsigned int)(
      (params->output_elements + NVK_CUDNN_REDUCE_THREADS - 1u) /
      NVK_CUDNN_REDUCE_THREADS);
  void *kernel_params[] = {(void *)params};
  const CUresult result = cuLaunchKernel(
      function, grid, 1, 1, NVK_CUDNN_REDUCE_THREADS, 1, 1, 0,
      (CUstream)stream, kernel_params, NULL);
  return result == CUDA_SUCCESS ? CUDNN_STATUS_SUCCESS
                                : CUDNN_STATUS_EXECUTION_FAILED_CUDA_DRIVER;
}

cudnnStatus_t nvk_cudnn_reduce_graph_prepare(cudnnHandle_t handle) {
  cudnnStatus_t status = nvk_cudnn_pooling_internal_validate_handle(handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  CUfunction function = NULL;
  return reduce_kernel_for_current_context(&function);
}

static bool reduce_graph_tensor_span(int rank, const int64_t *dimensions,
                                     const int64_t *strides,
                                     size_t element_bytes, size_t *span) {
  if (rank < 2 || rank > (int)NVK_CUDNN_REDUCE_RANK || !dimensions ||
      !strides || !span || !element_bytes)
    return false;
  uint64_t last_element = 0;
  for (int axis = 0; axis < rank; ++axis) {
    if (dimensions[axis] <= 0 || strides[axis] < 0 ||
        (uint64_t)dimensions[axis] > UINT32_MAX ||
        (uint64_t)strides[axis] > UINT32_MAX)
      return false;
    const uint64_t extent = (uint64_t)(dimensions[axis] - 1);
    const uint64_t stride = (uint64_t)strides[axis];
    if (extent && stride > (UINT64_MAX - last_element) / extent)
      return false;
    last_element += extent * stride;
  }
  if (last_element == UINT64_MAX ||
      last_element + 1u > SIZE_MAX / element_bytes)
    return false;
  *span = (size_t)(last_element + 1u) * element_bytes;
  return true;
}

cudnnStatus_t nvk_cudnn_reduce_graph_launch(
    cudnnHandle_t handle, cudnnReduceTensorOp_t operation,
    cudnnDataType_t x_type, int rank,
    const int64_t *x_dimensions, const int64_t *x_strides,
    const int64_t *y_dimensions, const int64_t *y_strides,
    size_t x_span_bytes, size_t y_span_bytes, const void *x, void *y) {
  cudnnStatus_t status = nvk_cudnn_pooling_internal_validate_handle(handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (operation != CUDNN_REDUCE_TENSOR_ADD &&
      operation != CUDNN_REDUCE_TENSOR_MIN &&
      operation != CUDNN_REDUCE_TENSOR_MAX)
    return CUDNN_STATUS_NOT_SUPPORTED;
  const size_t x_element_bytes = nvk_cudnn_float_storage_bytes(x_type);
  if (!x_element_bytes)
    return CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;

  size_t actual_x_span = 0;
  size_t actual_y_span = 0;
  if (!reduce_graph_tensor_span(rank, x_dimensions, x_strides,
                                x_element_bytes, &actual_x_span) ||
      !reduce_graph_tensor_span(rank, y_dimensions, y_strides,
                                sizeof(float), &actual_y_span) ||
      actual_x_span != x_span_bytes || actual_y_span != y_span_bytes)
    return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;

  nvk_cudnn_reduce_f32_params params;
  memset(&params, 0, sizeof(params));
  uint64_t output_elements = 1;
  uint64_t reduction_elements = 1;
  bool has_reduced_axis = false;
  for (size_t axis = 0; axis < NVK_CUDNN_REDUCE_RANK; ++axis) {
    const bool present = axis < (size_t)rank;
    const uint32_t x_extent =
        present ? (uint32_t)x_dimensions[axis] : 1u;
    const uint32_t y_extent =
        present ? (uint32_t)y_dimensions[axis] : 1u;
    const uint32_t x_stride =
        present ? (uint32_t)x_strides[axis] : 0u;
    const uint32_t y_stride =
        present ? (uint32_t)y_strides[axis] : 0u;
    if (x_extent != y_extent && y_extent != 1u)
      return CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
    if (output_elements > CUDNN_REDUCE_MAX_ELEMENTS / y_extent)
      return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    output_elements *= y_extent;
    const uint32_t reduced_extent = y_extent == 1u && x_extent > 1u
                                        ? x_extent
                                        : 1u;
    if (reduced_extent > 1u) {
      has_reduced_axis = true;
      if (reduction_elements >
          CUDNN_REDUCE_MAX_ELEMENTS / reduced_extent)
        return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
      reduction_elements *= reduced_extent;
    }
    params.x_dimensions[axis] = x_extent;
    params.y_dimensions[axis] = y_extent;
    params.x_strides[axis] = x_stride;
    params.y_strides[axis] = y_stride;
    params.reduce_dimensions[axis] = reduced_extent;
  }
  if (!has_reduced_axis)
    return CUDNN_STATUS_BAD_PARAM;

  status = reduce_validate_device_pointer(x, x_span_bytes, x_element_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = reduce_validate_device_pointer(y, y_span_bytes, sizeof(float));
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (nvk_cudnn_pooling_internal_ranges_overlap(x, x_span_bytes, y,
                                                y_span_bytes))
    return CUDNN_STATUS_BAD_PARAM;

  params.x = (uint64_t)(uintptr_t)x;
  params.y = (uint64_t)(uintptr_t)y;
  params.operation = (uint32_t)operation;
  params.nan_propagation = 1u;
  params.output_elements = output_elements;
  params.reduce_elements = reduction_elements;
  params.storage_types = reduce_storage_type_code(x_type);
  params.alpha = 1.0f;
  params.beta = 0.0f;
  return reduce_launch_params(handle, &params);
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnCreateReduceTensorDescriptor(
    cudnnReduceTensorDescriptor_t *out) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = nvk_cudnn_pooling_internal_require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (!out) {
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    goto done;
  }
  *out = NULL;
  cudnnReduceTensorDescriptor_t descriptor = calloc(1, sizeof(*descriptor));
  if (!descriptor) {
    status = CUDNN_STATUS_ALLOC_FAILED;
    goto done;
  }
  descriptor->next = g_reduce_descriptors;
  g_reduce_descriptors = descriptor;
  *out = descriptor;
  status = CUDNN_STATUS_SUCCESS;
done:
  return reduce_record(status, "cudnnCreateReduceTensorDescriptor");
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnDestroyReduceTensorDescriptor(
    cudnnReduceTensorDescriptor_t candidate) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = nvk_cudnn_pooling_internal_require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  cudnnReduceTensorDescriptor_t *link = &g_reduce_descriptors;
  while (*link && *link != candidate)
    link = &(*link)->next;
  if (!*link) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  cudnnReduceTensorDescriptor_t descriptor = *link;
  *link = descriptor->next;
  free(descriptor);
  status = CUDNN_STATUS_SUCCESS;
done:
  return reduce_record(status, "cudnnDestroyReduceTensorDescriptor");
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSetReduceTensorDescriptor(
    cudnnReduceTensorDescriptor_t candidate,
    cudnnReduceTensorOp_t operation, cudnnDataType_t compute_type,
    cudnnNanPropagation_t nan_propagation,
    cudnnReduceTensorIndices_t indices, cudnnIndicesType_t indices_type) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = nvk_cudnn_pooling_internal_require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  cudnnReduceTensorDescriptor_t descriptor = find_reduce_descriptor(candidate);
  if (!descriptor || !reduce_operation_valid(operation) ||
      (nan_propagation != CUDNN_NOT_PROPAGATE_NAN &&
       nan_propagation != CUDNN_PROPAGATE_NAN) ||
      (indices != CUDNN_REDUCE_TENSOR_NO_INDICES &&
       indices != CUDNN_REDUCE_TENSOR_FLATTENED_INDICES) ||
      !reduce_indices_type_valid(indices_type)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  if (operation == CUDNN_REDUCE_TENSOR_MUL_NO_ZEROS) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }
  if (compute_type != CUDNN_DATA_FLOAT) {
    status = CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
    goto done;
  }
  if (indices == CUDNN_REDUCE_TENSOR_FLATTENED_INDICES &&
      indices_type != CUDNN_32BIT_INDICES) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }
  descriptor->operation = operation;
  descriptor->compute_type = compute_type;
  descriptor->nan_propagation = nan_propagation;
  descriptor->indices = indices;
  descriptor->indices_type = indices_type;
  descriptor->configured = true;
  status = CUDNN_STATUS_SUCCESS;
done:
  return reduce_record(status, "cudnnSetReduceTensorDescriptor");
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetReduceTensorDescriptor(
    const cudnnReduceTensorDescriptor_t candidate,
    cudnnReduceTensorOp_t *operation, cudnnDataType_t *compute_type,
    cudnnNanPropagation_t *nan_propagation,
    cudnnReduceTensorIndices_t *indices,
    cudnnIndicesType_t *indices_type) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = nvk_cudnn_pooling_internal_require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  cudnnReduceTensorDescriptor_t descriptor =
      find_reduce_descriptor((cudnnReduceTensorDescriptor_t)candidate);
  if (!descriptor || !descriptor->configured) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  if (!operation || !compute_type || !nan_propagation || !indices ||
      !indices_type) {
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    goto done;
  }
  *operation = descriptor->operation;
  *compute_type = descriptor->compute_type;
  *nan_propagation = descriptor->nan_propagation;
  *indices = descriptor->indices;
  *indices_type = descriptor->indices_type;
  status = CUDNN_STATUS_SUCCESS;
done:
  return reduce_record(status, "cudnnGetReduceTensorDescriptor");
}

static cudnnStatus_t reduce_query_size(
    cudnnHandle_t handle, const cudnnReduceTensorDescriptor_t candidate,
    const cudnnTensorDescriptor_t input_desc,
    const cudnnTensorDescriptor_t output_desc, size_t *size_in_bytes,
    bool indices_size, const char *operation) {
  if (!size_in_bytes)
    return reduce_record(CUDNN_STATUS_BAD_PARAM_NULL_POINTER, operation);
  cudnnStatus_t status = nvk_cudnn_pooling_internal_validate_handle(handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return reduce_record(status, operation);
  cudnnReduceTensorDescriptor_t descriptor =
      find_reduce_descriptor((cudnnReduceTensorDescriptor_t)candidate);
  if (!descriptor || !descriptor->configured)
    return reduce_record(CUDNN_STATUS_BAD_PARAM, operation);
  cudnn_reduce_problem problem;
  status = reduce_problem_init(descriptor,
                              (cudnnTensorDescriptor_t)input_desc,
                              (cudnnTensorDescriptor_t)output_desc, &problem);
  if (status == CUDNN_STATUS_SUCCESS && indices_size &&
      descriptor->indices == CUDNN_REDUCE_TENSOR_FLATTENED_INDICES &&
      descriptor->operation != CUDNN_REDUCE_TENSOR_MIN &&
      descriptor->operation != CUDNN_REDUCE_TENSOR_MAX)
    status = CUDNN_STATUS_NOT_SUPPORTED;
  if (status == CUDNN_STATUS_SUCCESS && indices_size &&
      descriptor->indices == CUDNN_REDUCE_TENSOR_FLATTENED_INDICES &&
      descriptor->indices_type != CUDNN_32BIT_INDICES)
    status = CUDNN_STATUS_NOT_SUPPORTED;
  if (status == CUDNN_STATUS_SUCCESS && indices_size &&
      descriptor->indices == CUDNN_REDUCE_TENSOR_FLATTENED_INDICES &&
      problem.output_elements > SIZE_MAX / sizeof(uint32_t))
    status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  if (status == CUDNN_STATUS_SUCCESS && indices_size &&
      descriptor->indices == CUDNN_REDUCE_TENSOR_FLATTENED_INDICES)
    *size_in_bytes = (size_t)problem.output_elements * sizeof(uint32_t);
  else if (status == CUDNN_STATUS_SUCCESS)
    *size_in_bytes = 0;
  return reduce_record(status, operation);
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetReductionWorkspaceSize(
    cudnnHandle_t handle, const cudnnReduceTensorDescriptor_t reduce_desc,
    const cudnnTensorDescriptor_t a_desc,
    const cudnnTensorDescriptor_t c_desc, size_t *size_in_bytes) {
  NVK_CUDNN_API_GUARD();
  return reduce_query_size(handle, reduce_desc, a_desc, c_desc, size_in_bytes,
                           false, "cudnnGetReductionWorkspaceSize");
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetReductionIndicesSize(
    cudnnHandle_t handle, const cudnnReduceTensorDescriptor_t reduce_desc,
    const cudnnTensorDescriptor_t a_desc,
    const cudnnTensorDescriptor_t c_desc, size_t *size_in_bytes) {
  NVK_CUDNN_API_GUARD();
  return reduce_query_size(handle, reduce_desc, a_desc, c_desc, size_in_bytes,
                           true, "cudnnGetReductionIndicesSize");
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnReduceTensor(
    cudnnHandle_t handle,
    const cudnnReduceTensorDescriptor_t reduce_tensor_desc, void *indices,
    size_t indices_size_in_bytes, void *workspace,
    size_t workspace_size_in_bytes, const void *alpha,
    const cudnnTensorDescriptor_t a_desc, const void *a, const void *beta,
    const cudnnTensorDescriptor_t c_desc, void *c) {
  NVK_CUDNN_API_GUARD();
  (void)workspace;
  (void)workspace_size_in_bytes;
  cudnnStatus_t status = nvk_cudnn_pooling_internal_validate_handle(handle);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  cudnnReduceTensorDescriptor_t descriptor = find_reduce_descriptor(
      (cudnnReduceTensorDescriptor_t)reduce_tensor_desc);
  if (!descriptor || !descriptor->configured) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  if (descriptor->indices == CUDNN_REDUCE_TENSOR_FLATTENED_INDICES &&
      descriptor->operation != CUDNN_REDUCE_TENSOR_MIN &&
      descriptor->operation != CUDNN_REDUCE_TENSOR_MAX) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }
  if (descriptor->indices == CUDNN_REDUCE_TENSOR_FLATTENED_INDICES &&
      descriptor->indices_type != CUDNN_32BIT_INDICES) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }
  if (!alpha || !beta) {
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    goto done;
  }
  cudnn_reduce_problem problem;
  status = reduce_problem_init(
      descriptor, (cudnnTensorDescriptor_t)a_desc,
      (cudnnTensorDescriptor_t)c_desc, &problem);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (descriptor->indices == CUDNN_REDUCE_TENSOR_FLATTENED_INDICES &&
      problem.reduction_elements > UINT32_MAX) {
    status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    goto done;
  }
  size_t indices_bytes = 0;
  if (descriptor->indices == CUDNN_REDUCE_TENSOR_FLATTENED_INDICES) {
    if (problem.output_elements > SIZE_MAX / sizeof(uint32_t)) {
      status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
      goto done;
    }
    indices_bytes = (size_t)problem.output_elements * sizeof(uint32_t);
    if (indices_size_in_bytes < indices_bytes) {
      status = CUDNN_STATUS_INVALID_VALUE;
      goto done;
    }
    status = reduce_validate_device_pointer(indices, indices_bytes,
                                            sizeof(uint32_t));
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
    if (nvk_cudnn_pooling_internal_ranges_overlap(
            indices, indices_bytes, a, problem.input_span) ||
        nvk_cudnn_pooling_internal_ranges_overlap(
            indices, indices_bytes, c, problem.output_span)) {
      status = CUDNN_STATUS_BAD_PARAM;
      goto done;
    }
  }
  status = reduce_validate_device_pointer(
      a, problem.input_span,
      nvk_cudnn_float_storage_bytes(problem.input.data_type));
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = reduce_validate_device_pointer(
      c, problem.output_span,
      nvk_cudnn_float_storage_bytes(problem.output.data_type));
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (nvk_cudnn_pooling_internal_ranges_overlap(
          a, problem.input_span, c, problem.output_span)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }

  nvk_cudnn_reduce_f32_params params;
  memset(&params, 0, sizeof(params));
  params.x = (uint64_t)(uintptr_t)a;
  params.y = (uint64_t)(uintptr_t)c;
  params.indices = (uint64_t)(uintptr_t)indices;
  for (size_t axis = 0; axis < NVK_CUDNN_REDUCE_RANK; ++axis) {
    params.x_dimensions[axis] = (uint32_t)problem.input.dimensions[axis];
    params.y_dimensions[axis] = (uint32_t)problem.output.dimensions[axis];
    params.x_strides[axis] = (uint32_t)problem.input.strides[axis];
    params.y_strides[axis] = (uint32_t)problem.output.strides[axis];
    params.reduce_dimensions[axis] = problem.reduction_dimensions[axis];
  }
  params.storage_types =
      reduce_storage_type_code(problem.input.data_type) |
      (reduce_storage_type_code(problem.output.data_type) <<
       NVK_CUDNN_REDUCE_TYPE_SHIFT);
  params.operation = (uint32_t)descriptor->operation;
  params.nan_propagation =
      descriptor->nan_propagation == CUDNN_PROPAGATE_NAN ? 1u : 0u;
  params.output_elements = problem.output_elements;
  params.reduce_elements = problem.reduction_elements;
  memcpy(&params.alpha, alpha, sizeof(params.alpha));
  memcpy(&params.beta, beta, sizeof(params.beta));

  status = reduce_launch_params(handle, &params);
done:
  return reduce_record(status, "cudnnReduceTensor");
}
