#define _DARWIN_C_SOURCE 1
#include "cuda_subset.h"
#include "cudnn_api_lock.h"
#include "include/cudnn.h"
#include "cudnn_error_internal.h"
#include "cudnn_pooling_internal.h"
#include "kernels/cudnn/ctc_f32_abi.h"

#include <dlfcn.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define NVK_CUDNN_CTC_KERNEL_ENV "NVK_CUDNN_CTC_CUBIN"
#define NVK_CUDNN_CTC_PREPROCESS_NAME "nvk_cudnn_ctc_preprocess_f32_v1"
#define NVK_CUDNN_CTC_LOSS_NAME "nvk_cudnn_ctc_loss_f32_v1"
#define NVK_CUDNN_CTC_MAX_ELEMENTS UINT64_C(0x80000000)

struct cudnnCTCLossStruct {
  pthread_t owner;
  bool configured;
  cudnnDataType_t compute_type;
  cudnnLossNormalizationMode_t normalization;
  cudnnCTCGradMode_t gradient_mode;
  int max_label_length;
  struct cudnnCTCLossStruct *next;
};

struct ctc_module_cache {
  CUcontext context;
  unsigned long long context_id;
  CUmodule module;
  CUfunction preprocess;
  CUfunction loss;
  struct ctc_module_cache *next;
};

struct ctc_tensor_shape {
  int rank;
  int time_steps;
  int batch_size;
  int alphabet_size;
  int dimensions[4];
  int strides[4];
  size_t bytes;
};

struct ctc_workspace_layout {
  size_t log_probs;
  size_t alpha;
  size_t beta;
  size_t labels;
  size_t label_lengths;
  size_t input_lengths;
  size_t bytes;
  uint32_t max_label_length;
  uint32_t label_capacity;
};

static cudnnCTCLossDescriptor_t g_ctc_descriptors;
static struct ctc_module_cache *g_ctc_modules;

static cudnnStatus_t ctc_record(cudnnStatus_t status, const char *operation) {
  nvk_cudnn_error_record(status, operation, NULL);
  return status;
}

static cudnnStatus_t ctc_map_driver_error(CUresult result) {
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

static cudnnCTCLossDescriptor_t ctc_find_descriptor(
    cudnnCTCLossDescriptor_t candidate) {
  for (cudnnCTCLossDescriptor_t item = g_ctc_descriptors; item;
       item = item->next)
    if (item == candidate)
      return item;
  return NULL;
}

static cudnnStatus_t ctc_validate_descriptor(
    cudnnCTCLossDescriptor_t candidate,
    cudnnCTCLossDescriptor_t *descriptor_out, bool require_configured) {
  cudnnStatus_t status = nvk_cudnn_pooling_internal_require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  cudnnCTCLossDescriptor_t descriptor = ctc_find_descriptor(candidate);
  if (!descriptor || !pthread_equal(descriptor->owner, pthread_self()))
    return CUDNN_STATUS_BAD_PARAM;
  if (require_configured && !descriptor->configured)
    return CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED;
  if (descriptor_out)
    *descriptor_out = descriptor;
  return CUDNN_STATUS_SUCCESS;
}

static bool ctc_normalization_valid(cudnnLossNormalizationMode_t mode) {
  return mode == CUDNN_LOSS_NORMALIZATION_NONE ||
         mode == CUDNN_LOSS_NORMALIZATION_SOFTMAX;
}

static bool ctc_algorithm_valid(cudnnCTCLossAlgo_t algorithm) {
  return algorithm == CUDNN_CTC_LOSS_ALGO_DETERMINISTIC ||
         algorithm == CUDNN_CTC_LOSS_ALGO_NON_DETERMINISTIC;
}

static cudnnStatus_t ctc_validate_algorithm_limit(
    cudnnCTCLossAlgo_t algorithm, uint32_t max_label_length) {
  if (!ctc_algorithm_valid(algorithm))
    return CUDNN_STATUS_NOT_SUPPORTED;
  if ((algorithm == CUDNN_CTC_LOSS_ALGO_DETERMINISTIC &&
       max_label_length >= 256u) ||
      (algorithm == CUDNN_CTC_LOSS_ALGO_NON_DETERMINISTIC &&
       max_label_length >= 2048u))
    return CUDNN_STATUS_NOT_SUPPORTED;
  if (max_label_length > NVK_CUDNN_CTC_MAX_LABEL_LENGTH)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t ctc_validate_descriptor_values(
    cudnnDataType_t compute_type, cudnnLossNormalizationMode_t normalization,
    cudnnCTCGradMode_t gradient_mode, int max_label_length) {
  if (compute_type != CUDNN_DATA_FLOAT)
    return CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
  if (!ctc_normalization_valid(normalization) ||
      (gradient_mode != CUDNN_CTC_ZERO_OOB_GRADIENTS &&
       gradient_mode != CUDNN_CTC_SKIP_OOB_GRADIENTS) ||
      max_label_length < 0)
    return CUDNN_STATUS_BAD_PARAM;
  if ((uint32_t)max_label_length > NVK_CUDNN_CTC_MAX_LABEL_LENGTH)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t ctc_apply_descriptor(
    cudnnCTCLossDescriptor_t descriptor, cudnnDataType_t compute_type,
    cudnnLossNormalizationMode_t normalization,
    cudnnCTCGradMode_t gradient_mode, int max_label_length) {
  cudnnStatus_t status = ctc_validate_descriptor_values(
      compute_type, normalization, gradient_mode, max_label_length);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  descriptor->compute_type = compute_type;
  descriptor->normalization = normalization;
  descriptor->gradient_mode = gradient_mode;
  descriptor->max_label_length = max_label_length;
  descriptor->configured = true;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t ctc_tensor_shape(cudnnTensorDescriptor_t descriptor,
                                      struct ctc_tensor_shape *shape) {
  if (!descriptor || !shape)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  memset(shape, 0, sizeof(*shape));
  cudnnDataType_t data_type = CUDNN_DATA_FLOAT;
  int rank = 0;
  cudnnStatus_t status = cudnnGetTensorNdDescriptor(
      descriptor, 4, &data_type, &rank, shape->dimensions, shape->strides);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (data_type != CUDNN_DATA_FLOAT)
    return CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
  if (rank != 3 && rank != 4)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  shape->rank = rank;
  shape->time_steps = shape->dimensions[0];
  shape->batch_size = shape->dimensions[1];
  shape->alphabet_size = shape->dimensions[2];
  if (shape->time_steps <= 0 || shape->batch_size <= 0 ||
      shape->alphabet_size <= 0)
    return CUDNN_STATUS_BAD_PARAM;
  if (rank == 4 && shape->dimensions[3] != 1)
    return CUDNN_STATUS_NOT_SUPPORTED_LAYOUT;
  if (shape->time_steps > (int)NVK_CUDNN_CTC_MAX_TIME ||
      shape->batch_size > (int)NVK_CUDNN_CTC_MAX_BATCH ||
      shape->alphabet_size > (int)NVK_CUDNN_CTC_MAX_ALPHABET)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  const uint64_t frame_elements =
      (uint64_t)shape->batch_size * (uint64_t)shape->alphabet_size;
  const uint64_t all_elements =
      frame_elements * (uint64_t)shape->time_steps;
  if (frame_elements > INT_MAX || all_elements > NVK_CUDNN_CTC_MAX_ELEMENTS ||
      shape->strides[0] != (int)frame_elements ||
      shape->strides[1] != shape->alphabet_size ||
      shape->strides[2] != 1 || (rank == 4 && shape->strides[3] != 1))
    return CUDNN_STATUS_NOT_SUPPORTED_LAYOUT;
  shape->bytes = (size_t)all_elements * sizeof(float);
  return CUDNN_STATUS_SUCCESS;
}

static bool ctc_same_shape(const struct ctc_tensor_shape *left,
                           const struct ctc_tensor_shape *right) {
  return left->rank == right->rank &&
         left->time_steps == right->time_steps &&
         left->batch_size == right->batch_size &&
         left->alphabet_size == right->alphabet_size &&
         memcmp(left->dimensions, right->dimensions,
                (size_t)left->rank * sizeof(int)) == 0 &&
         memcmp(left->strides, right->strides,
                (size_t)left->rank * sizeof(int)) == 0;
}

static cudnnStatus_t ctc_validate_tensor_pair(
    cudnnTensorDescriptor_t probs_desc, cudnnTensorDescriptor_t gradients_desc,
    struct ctc_tensor_shape *probs_shape, bool require_gradients) {
  cudnnStatus_t status = ctc_tensor_shape(probs_desc, probs_shape);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (require_gradients && !gradients_desc)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  if (!gradients_desc)
    return CUDNN_STATUS_SUCCESS;
  struct ctc_tensor_shape gradients_shape;
  status = ctc_tensor_shape(gradients_desc, &gradients_shape);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  return ctc_same_shape(probs_shape, &gradients_shape)
             ? CUDNN_STATUS_SUCCESS
             : CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH;
}

static bool ctc_checked_add_size(size_t left, size_t right, size_t *sum) {
  if (!sum || left > SIZE_MAX - right)
    return false;
  *sum = left + right;
  return true;
}

static bool ctc_checked_mul_size(size_t left, size_t right, size_t *product) {
  if (!product || (right != 0 && left > SIZE_MAX / right))
    return false;
  *product = left * right;
  return true;
}

static bool ctc_append_region(size_t *offset, size_t bytes, size_t *region) {
  if (!offset || !region || *offset > SIZE_MAX - 15u)
    return false;
  *offset = (*offset + 15u) & ~(size_t)15u;
  *region = *offset;
  return ctc_checked_add_size(*offset, bytes, offset);
}

static cudnnStatus_t ctc_workspace_layout(
    const struct ctc_tensor_shape *shape, uint32_t max_label_length,
    uint32_t label_capacity, bool gradients, bool host_label_staging,
    struct ctc_workspace_layout *layout) {
  if (!shape || !layout)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  memset(layout, 0, sizeof(*layout));
  layout->max_label_length = max_label_length;
  layout->label_capacity = label_capacity;
  const uint32_t max_states = 2u * max_label_length + 1u;
  size_t elements = 0;
  size_t bytes = 0;
  size_t offset = 0;
  if (!ctc_checked_mul_size((size_t)shape->time_steps,
                            (size_t)shape->batch_size, &elements) ||
      !ctc_checked_mul_size(elements, (size_t)shape->alphabet_size,
                            &elements) ||
      !ctc_checked_mul_size(elements, sizeof(float), &bytes) ||
      !ctc_append_region(&offset, bytes, &layout->log_probs))
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  if (!ctc_checked_mul_size((size_t)shape->time_steps,
                            (size_t)shape->batch_size, &elements) ||
      !ctc_checked_mul_size(elements, (size_t)max_states, &elements) ||
      !ctc_checked_mul_size(elements, sizeof(float), &bytes) ||
      !ctc_append_region(&offset, bytes, &layout->alpha))
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  if (gradients) {
    if (!ctc_checked_mul_size((size_t)shape->batch_size, 2u, &elements) ||
        !ctc_checked_mul_size(elements, (size_t)max_states, &elements) ||
        !ctc_checked_mul_size(elements, sizeof(float), &bytes) ||
        !ctc_append_region(&offset, bytes, &layout->beta))
      return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  }
  if (host_label_staging) {
    if (!ctc_checked_mul_size((size_t)label_capacity, sizeof(int), &bytes) ||
        !ctc_append_region(&offset, bytes, &layout->labels) ||
        !ctc_checked_mul_size((size_t)shape->batch_size, sizeof(int), &bytes) ||
        !ctc_append_region(&offset, bytes, &layout->label_lengths) ||
        !ctc_append_region(&offset, bytes, &layout->input_lengths))
      return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  }
  if (offset > (size_t)NVK_CUDNN_CTC_MAX_ELEMENTS * sizeof(float))
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  layout->bytes = offset ? offset : 16u;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t ctc_validate_host_labels(
    const struct ctc_tensor_shape *shape, const int *labels,
    const int *label_lengths, const int *input_lengths,
    cudnnCTCLossAlgo_t algorithm, int descriptor_max_label_length,
    uint32_t *max_label_length, uint32_t *label_capacity) {
  if (!shape || !label_lengths || !input_lengths || !max_label_length ||
      !label_capacity)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  uint64_t total = 0;
  uint32_t maximum = 0;
  for (int batch = 0; batch < shape->batch_size; ++batch) {
    const int label_length = label_lengths[batch];
    const int input_length = input_lengths[batch];
    if (label_length < 0 || input_length < 0 ||
        input_length > shape->time_steps)
      return CUDNN_STATUS_BAD_PARAM;
    if ((uint32_t)label_length > maximum)
      maximum = (uint32_t)label_length;
    if (descriptor_max_label_length > 0 &&
        label_length > descriptor_max_label_length)
      return CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND;
    total += (uint32_t)label_length;
    if (total > NVK_CUDNN_CTC_MAX_ELEMENTS || total > UINT32_MAX)
      return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  }
  cudnnStatus_t status = ctc_validate_algorithm_limit(algorithm, maximum);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (total != 0 && !labels)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  for (uint64_t index = 0; index < total; ++index)
    if (labels[index] <= 0 || labels[index] >= shape->alphabet_size)
      return CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND;
  *max_label_length = maximum;
  *label_capacity = (uint32_t)total;
  return CUDNN_STATUS_SUCCESS;
}

static bool ctc_find_kernel_path(char *path, size_t capacity) {
  const char *override = getenv(NVK_CUDNN_CTC_KERNEL_ENV);
  if (override && *override) {
    int length = snprintf(path, capacity, "%s", override);
    return length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0;
  }
  Dl_info info;
  if (dladdr((const void *)(uintptr_t)cudnnCTCLoss, &info) == 0 ||
      !info.dli_fname)
    return false;
  char library_path[PATH_MAX];
  const size_t name_length = strlen(info.dli_fname);
  if (name_length >= sizeof(library_path))
    return false;
  memcpy(library_path, info.dli_fname, name_length + 1u);
  char *slash = strrchr(library_path, '/');
  if (!slash)
    return false;
  *slash = '\0';
  static const char *const candidates[] = {
      "../kernels/cudnn/ctc_f32.sm_86.cubin",
      "../../kernels/cudnn/ctc_f32.sm_86.cubin",
      "../cuda/kernels/cudnn/ctc_f32.sm_86.cubin",
      "kernels/cudnn/ctc_f32.sm_86.cubin",
      "../share/nvk-cuda/kernels/cudnn/ctc_f32.sm_86.cubin"};
  for (size_t index = 0; index < sizeof(candidates) / sizeof(candidates[0]);
       ++index) {
    const int length = snprintf(path, capacity, "%s/%s", library_path,
                                candidates[index]);
    if (length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0)
      return true;
  }
  return false;
}

static CUresult ctc_load_function(CUmodule module, const char *name,
                                  size_t expected_size,
                                  CUfunction *function) {
  CUresult result = cuModuleGetFunction(function, module, name);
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
  return offset == 0 && bytes == expected_size ? CUDA_SUCCESS
                                                : CUDA_ERROR_INVALID_IMAGE;
}

static void ctc_discard_destroyed_contexts(void) {
  struct ctc_module_cache **link = &g_ctc_modules;
  while (*link) {
    struct ctc_module_cache *entry = *link;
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

static cudnnStatus_t ctc_ensure_kernels(struct ctc_module_cache **cache_out) {
  if (!cache_out)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  *cache_out = NULL;
  CUcontext context = NULL;
  CUresult result = cuCtxGetCurrent(&context);
  if (result != CUDA_SUCCESS)
    return ctc_map_driver_error(result);
  if (!context)
    return CUDNN_STATUS_NOT_INITIALIZED;
  unsigned long long context_id = 0;
  result = cuCtxGetId(context, &context_id);
  if (result != CUDA_SUCCESS)
    return ctc_map_driver_error(result);
  ctc_discard_destroyed_contexts();
  for (struct ctc_module_cache *entry = g_ctc_modules; entry;
       entry = entry->next) {
    if (entry->context == context && entry->context_id == context_id) {
      *cache_out = entry;
      return CUDNN_STATUS_SUCCESS;
    }
  }
  char path[PATH_MAX];
  if (!ctc_find_kernel_path(path, sizeof(path)))
    return CUDNN_STATUS_NOT_SUPPORTED;
  struct ctc_module_cache *entry = calloc(1, sizeof(*entry));
  if (!entry)
    return CUDNN_STATUS_INTERNAL_ERROR_HOST_ALLOCATION_FAILED;
  result = cuModuleLoad(&entry->module, path);
  if (result != CUDA_SUCCESS)
    goto load_failed;
  result = ctc_load_function(entry->module, NVK_CUDNN_CTC_PREPROCESS_NAME,
                             sizeof(nvk_cudnn_ctc_preprocess_params),
                             &entry->preprocess);
  if (result == CUDA_SUCCESS)
    result = ctc_load_function(entry->module, NVK_CUDNN_CTC_LOSS_NAME,
                               sizeof(nvk_cudnn_ctc_loss_params),
                               &entry->loss);
  if (result != CUDA_SUCCESS) {
    (void)cuModuleUnload(entry->module);
    goto load_failed;
  }
  entry->context = context;
  entry->context_id = context_id;
  entry->next = g_ctc_modules;
  g_ctc_modules = entry;
  *cache_out = entry;
  return CUDNN_STATUS_SUCCESS;

load_failed: {
  cudnnStatus_t status = ctc_map_driver_error(result);
  free(entry);
  return status;
}
}

static cudnnStatus_t ctc_device_pointer(const void *pointer, size_t required,
                                       bool optional, uint32_t *capacity_out) {
  if (capacity_out)
    *capacity_out = 0;
  if (required == 0 && optional && !pointer)
    return CUDNN_STATUS_SUCCESS;
  if (!pointer)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  if (((uintptr_t)pointer & (sizeof(uint32_t) - 1u)) != 0)
    return CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER;
  /* Version 8 supplies the label count on the device. Verify that a
   * non-NULL labels pointer refers to live storage before querying its size. */
  cudnnStatus_t status = nvk_cudnn_pooling_internal_validate_device_span(
      pointer, required ? required : 1u);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  CUdeviceptr base = 0;
  size_t allocation_size = 0;
  CUresult result = cuMemGetAddressRange_v2(
      &base, &allocation_size, (CUdeviceptr)(uintptr_t)pointer);
  if (result != CUDA_SUCCESS)
    return ctc_map_driver_error(result);
  const CUdeviceptr address = (CUdeviceptr)(uintptr_t)pointer;
  if (address < base || address - base > allocation_size)
    return CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND;
  const size_t remaining = allocation_size - (size_t)(address - base);
  if (capacity_out) {
    const size_t capacity = remaining / sizeof(int);
    *capacity_out = capacity > UINT32_MAX ? UINT32_MAX : (uint32_t)capacity;
  }
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t ctc_validate_execution_buffers(
    const struct ctc_tensor_shape *shape,
    const struct ctc_workspace_layout *layout, const void *probs,
    const void *labels, const void *label_lengths, const void *input_lengths,
    void *costs, const void *gradients, void *workspace,
    size_t workspace_size, uint32_t *label_capacity_out) {
  cudnnStatus_t status = ctc_device_pointer(probs, shape->bytes, false, NULL);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = ctc_device_pointer(costs,
                              (size_t)shape->batch_size * sizeof(float), false,
                              NULL);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = ctc_device_pointer(label_lengths,
                              (size_t)shape->batch_size * sizeof(int), false,
                              NULL);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = ctc_device_pointer(input_lengths,
                              (size_t)shape->batch_size * sizeof(int), false,
                              NULL);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  const size_t label_bytes =
      (size_t)layout->label_capacity * sizeof(int);
  uint32_t label_capacity = 0;
  status = ctc_device_pointer(labels, label_bytes, true, &label_capacity);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = ctc_device_pointer(gradients, shape->bytes, true, NULL);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (!workspace || workspace_size < layout->bytes)
    return CUDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT;
  status = ctc_device_pointer(workspace, layout->bytes, false, NULL);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (label_capacity_out)
    *label_capacity_out = labels ? label_capacity : 0;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t ctc_launch(
    cudnnHandle_t handle, const struct ctc_tensor_shape *shape,
    cudnnCTCLossDescriptor_t descriptor, cudnnCTCLossAlgo_t algorithm,
    const void *probs, const void *labels, const void *label_lengths,
    const void *input_lengths, void *costs, void *gradients,
    const struct ctc_workspace_layout *layout, size_t workspace_size,
    void *workspace, uint32_t label_capacity) {
  cudnnStatus_t status = nvk_cudnn_pooling_internal_validate_handle(handle);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (!ctc_algorithm_valid(algorithm))
    return CUDNN_STATUS_NOT_SUPPORTED;
  cudaStream_t stream = NULL;
  status = cudnnGetStream(handle, &stream);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  struct ctc_module_cache *kernels = NULL;
  status = ctc_ensure_kernels(&kernels);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  const uint64_t workspace_address = (uint64_t)(uintptr_t)workspace;
  const uint64_t log_probs_address =
      workspace_address + (uint64_t)layout->log_probs;
  const uint64_t alpha_address = workspace_address + (uint64_t)layout->alpha;
  const uint64_t beta_address =
      gradients ? workspace_address + (uint64_t)layout->beta : 0;
  const uint64_t label_address =
      labels ? (uint64_t)(uintptr_t)labels
             : (layout->labels ? workspace_address + (uint64_t)layout->labels
                               : 0);
  nvk_cudnn_ctc_preprocess_params preprocess = {
      (uint64_t)(uintptr_t)probs,
      log_probs_address,
      (uint32_t)shape->time_steps,
      (uint32_t)shape->batch_size,
      (uint32_t)shape->alphabet_size,
      (uint32_t)descriptor->normalization};
  nvk_cudnn_ctc_loss_params loss = {
      log_probs_address,
      alpha_address,
      beta_address,
      label_address,
      (uint64_t)(uintptr_t)label_lengths,
      (uint64_t)(uintptr_t)input_lengths,
      (uint64_t)(uintptr_t)costs,
      (uint64_t)(uintptr_t)gradients,
      (uint32_t)shape->time_steps,
      (uint32_t)shape->batch_size,
      (uint32_t)shape->alphabet_size,
      layout->max_label_length,
      label_capacity,
      (uint32_t)descriptor->normalization,
      (uint32_t)descriptor->gradient_mode,
      gradients ? 1u : 0u};
  void *preprocess_arguments[] = {&preprocess};
  CUresult result = cuLaunchKernel(
      kernels->preprocess, (uint32_t)shape->time_steps,
      (uint32_t)shape->batch_size, 1, NVK_CUDNN_CTC_PREPROCESS_BLOCK, 1, 1,
      0, (CUstream)stream, preprocess_arguments, NULL);
  if (result != CUDA_SUCCESS)
    return ctc_map_driver_error(result);
  void *loss_arguments[] = {&loss};
  result = cuLaunchKernel(kernels->loss, (uint32_t)shape->batch_size, 1, 1, 1,
                          1, 1, 0, (CUstream)stream, loss_arguments, NULL);
  if (result != CUDA_SUCCESS)
    return ctc_map_driver_error(result);
  (void)workspace_size;
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnCreateCTCLossDescriptor(cudnnCTCLossDescriptor_t *ctc_loss_desc) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = nvk_cudnn_pooling_internal_require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (!ctc_loss_desc) {
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    goto done;
  }
  *ctc_loss_desc = NULL;
  cudnnCTCLossDescriptor_t descriptor = calloc(1, sizeof(*descriptor));
  if (!descriptor) {
    status = CUDNN_STATUS_INTERNAL_ERROR_HOST_ALLOCATION_FAILED;
    goto done;
  }
  descriptor->owner = pthread_self();
  descriptor->compute_type = CUDNN_DATA_FLOAT;
  descriptor->normalization = CUDNN_LOSS_NORMALIZATION_NONE;
  descriptor->gradient_mode = CUDNN_CTC_ZERO_OOB_GRADIENTS;
  descriptor->max_label_length = 0;
  descriptor->next = g_ctc_descriptors;
  g_ctc_descriptors = descriptor;
  *ctc_loss_desc = descriptor;
  status = CUDNN_STATUS_SUCCESS;
done:
  return ctc_record(status, "cudnnCreateCTCLossDescriptor");
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnDestroyCTCLossDescriptor(cudnnCTCLossDescriptor_t candidate) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = nvk_cudnn_pooling_internal_require_owner();
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (!candidate) {
    status = CUDNN_STATUS_SUCCESS;
    goto done;
  }
  cudnnCTCLossDescriptor_t *link = &g_ctc_descriptors;
  while (*link && *link != candidate)
    link = &(*link)->next;
  if (!*link || !pthread_equal((*link)->owner, pthread_self())) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  cudnnCTCLossDescriptor_t descriptor = *link;
  *link = descriptor->next;
  free(descriptor);
  status = CUDNN_STATUS_SUCCESS;
done:
  return ctc_record(status, "cudnnDestroyCTCLossDescriptor");
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnSetCTCLossDescriptor(cudnnCTCLossDescriptor_t candidate,
                          cudnnDataType_t compute_type) {
  NVK_CUDNN_API_GUARD();
  cudnnCTCLossDescriptor_t descriptor = NULL;
  cudnnStatus_t status = ctc_validate_descriptor(candidate, &descriptor, false);
  if (status == CUDNN_STATUS_SUCCESS)
    status = ctc_apply_descriptor(descriptor, compute_type,
                                  CUDNN_LOSS_NORMALIZATION_NONE,
                                  CUDNN_CTC_ZERO_OOB_GRADIENTS, 0);
  return ctc_record(status, "cudnnSetCTCLossDescriptor");
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnSetCTCLossDescriptorEx(cudnnCTCLossDescriptor_t candidate,
                            cudnnDataType_t compute_type,
                            cudnnLossNormalizationMode_t normalization,
                            cudnnNanPropagation_t gradient_mode) {
  NVK_CUDNN_API_GUARD();
  cudnnCTCLossDescriptor_t descriptor = NULL;
  cudnnStatus_t status = ctc_validate_descriptor(candidate, &descriptor, false);
  if (status == CUDNN_STATUS_SUCCESS &&
      gradient_mode != CUDNN_PROPAGATE_NAN &&
      gradient_mode != CUDNN_NOT_PROPAGATE_NAN)
    status = CUDNN_STATUS_BAD_PARAM;
  if (status == CUDNN_STATUS_SUCCESS)
    status = ctc_apply_descriptor(
        descriptor, compute_type, normalization,
        gradient_mode == CUDNN_PROPAGATE_NAN
            ? CUDNN_CTC_SKIP_OOB_GRADIENTS
            : CUDNN_CTC_ZERO_OOB_GRADIENTS,
        0);
  return ctc_record(status, "cudnnSetCTCLossDescriptorEx");
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnSetCTCLossDescriptor_v8(cudnnCTCLossDescriptor_t candidate,
                             cudnnDataType_t compute_type,
                             cudnnLossNormalizationMode_t normalization,
                             cudnnNanPropagation_t gradient_mode,
                             int max_label_length) {
  NVK_CUDNN_API_GUARD();
  cudnnCTCLossDescriptor_t descriptor = NULL;
  cudnnStatus_t status = ctc_validate_descriptor(candidate, &descriptor, false);
  if (status == CUDNN_STATUS_SUCCESS &&
      gradient_mode != CUDNN_PROPAGATE_NAN &&
      gradient_mode != CUDNN_NOT_PROPAGATE_NAN)
    status = CUDNN_STATUS_BAD_PARAM;
  if (status == CUDNN_STATUS_SUCCESS)
    status = ctc_apply_descriptor(
        descriptor, compute_type, normalization,
        gradient_mode == CUDNN_PROPAGATE_NAN
            ? CUDNN_CTC_SKIP_OOB_GRADIENTS
            : CUDNN_CTC_ZERO_OOB_GRADIENTS,
        max_label_length);
  return ctc_record(status, "cudnnSetCTCLossDescriptor_v8");
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnSetCTCLossDescriptor_v9(cudnnCTCLossDescriptor_t candidate,
                             cudnnDataType_t compute_type,
                             cudnnLossNormalizationMode_t normalization,
                             cudnnCTCGradMode_t gradient_mode,
                             int max_label_length) {
  NVK_CUDNN_API_GUARD();
  cudnnCTCLossDescriptor_t descriptor = NULL;
  cudnnStatus_t status = ctc_validate_descriptor(candidate, &descriptor, false);
  if (status == CUDNN_STATUS_SUCCESS)
    status = ctc_apply_descriptor(descriptor, compute_type, normalization,
                                  gradient_mode, max_label_length);
  return ctc_record(status, "cudnnSetCTCLossDescriptor_v9");
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetCTCLossDescriptor(cudnnCTCLossDescriptor_t candidate,
                          cudnnDataType_t *compute_type) {
  NVK_CUDNN_API_GUARD();
  cudnnCTCLossDescriptor_t descriptor = NULL;
  cudnnStatus_t status = ctc_validate_descriptor(candidate, &descriptor, true);
  if (status == CUDNN_STATUS_SUCCESS && !compute_type)
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  if (status == CUDNN_STATUS_SUCCESS)
    *compute_type = descriptor->compute_type;
  return ctc_record(status, "cudnnGetCTCLossDescriptor");
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetCTCLossDescriptorEx(cudnnCTCLossDescriptor_t candidate,
                            cudnnDataType_t *compute_type,
                            cudnnLossNormalizationMode_t *normalization,
                            cudnnNanPropagation_t *gradient_mode) {
  NVK_CUDNN_API_GUARD();
  cudnnCTCLossDescriptor_t descriptor = NULL;
  cudnnStatus_t status = ctc_validate_descriptor(candidate, &descriptor, true);
  if (status == CUDNN_STATUS_SUCCESS &&
      (!compute_type || !normalization || !gradient_mode))
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  if (status == CUDNN_STATUS_SUCCESS) {
    *compute_type = descriptor->compute_type;
    *normalization = descriptor->normalization;
    *gradient_mode = descriptor->gradient_mode == CUDNN_CTC_SKIP_OOB_GRADIENTS
                         ? CUDNN_PROPAGATE_NAN
                         : CUDNN_NOT_PROPAGATE_NAN;
  }
  return ctc_record(status, "cudnnGetCTCLossDescriptorEx");
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetCTCLossDescriptor_v8(cudnnCTCLossDescriptor_t candidate,
                             cudnnDataType_t *compute_type,
                             cudnnLossNormalizationMode_t *normalization,
                             cudnnNanPropagation_t *gradient_mode,
                             int *max_label_length) {
  NVK_CUDNN_API_GUARD();
  cudnnCTCLossDescriptor_t descriptor = NULL;
  cudnnStatus_t status = ctc_validate_descriptor(candidate, &descriptor, true);
  if (status == CUDNN_STATUS_SUCCESS &&
      (!compute_type || !normalization || !gradient_mode ||
       !max_label_length))
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  if (status == CUDNN_STATUS_SUCCESS) {
    *compute_type = descriptor->compute_type;
    *normalization = descriptor->normalization;
    *gradient_mode = descriptor->gradient_mode == CUDNN_CTC_SKIP_OOB_GRADIENTS
                         ? CUDNN_PROPAGATE_NAN
                         : CUDNN_NOT_PROPAGATE_NAN;
    *max_label_length = descriptor->max_label_length;
  }
  return ctc_record(status, "cudnnGetCTCLossDescriptor_v8");
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetCTCLossDescriptor_v9(cudnnCTCLossDescriptor_t candidate,
                             cudnnDataType_t *compute_type,
                             cudnnLossNormalizationMode_t *normalization,
                             cudnnCTCGradMode_t *gradient_mode,
                             int *max_label_length) {
  NVK_CUDNN_API_GUARD();
  cudnnCTCLossDescriptor_t descriptor = NULL;
  cudnnStatus_t status = ctc_validate_descriptor(candidate, &descriptor, true);
  if (status == CUDNN_STATUS_SUCCESS &&
      (!compute_type || !normalization || !gradient_mode ||
       !max_label_length))
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  if (status == CUDNN_STATUS_SUCCESS) {
    *compute_type = descriptor->compute_type;
    *normalization = descriptor->normalization;
    *gradient_mode = descriptor->gradient_mode;
    *max_label_length = descriptor->max_label_length;
  }
  return ctc_record(status, "cudnnGetCTCLossDescriptor_v9");
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetCTCLossWorkspaceSize(
    cudnnHandle_t handle, const cudnnTensorDescriptor_t probs_desc,
    const cudnnTensorDescriptor_t gradients_desc, const int *labels,
    const int *label_lengths, const int *input_lengths,
    cudnnCTCLossAlgo_t algorithm, cudnnCTCLossDescriptor_t candidate,
    size_t *size_in_bytes) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = nvk_cudnn_pooling_internal_validate_handle(handle);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  cudnnCTCLossDescriptor_t descriptor = NULL;
  status = ctc_validate_descriptor(candidate, &descriptor, true);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (!size_in_bytes) {
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    goto done;
  }
  struct ctc_tensor_shape shape;
  status = ctc_validate_tensor_pair(probs_desc, gradients_desc, &shape, false);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  uint32_t max_label_length = 0;
  uint32_t label_capacity = 0;
  status = ctc_validate_host_labels(
      &shape, labels, label_lengths, input_lengths, algorithm,
      descriptor->max_label_length, &max_label_length, &label_capacity);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  struct ctc_workspace_layout layout;
  status = ctc_workspace_layout(&shape, max_label_length, label_capacity,
                                gradients_desc != NULL, true, &layout);
  if (status == CUDNN_STATUS_SUCCESS)
    *size_in_bytes = layout.bytes;
done:
  return ctc_record(status, "cudnnGetCTCLossWorkspaceSize");
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetCTCLossWorkspaceSize_v8(
    cudnnHandle_t handle, cudnnCTCLossAlgo_t algorithm,
    cudnnCTCLossDescriptor_t candidate,
    const cudnnTensorDescriptor_t probs_desc,
    const cudnnTensorDescriptor_t gradients_desc, size_t *size_in_bytes) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = nvk_cudnn_pooling_internal_validate_handle(handle);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  cudnnCTCLossDescriptor_t descriptor = NULL;
  status = ctc_validate_descriptor(candidate, &descriptor, true);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (!size_in_bytes) {
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    goto done;
  }
  struct ctc_tensor_shape shape;
  status = ctc_validate_tensor_pair(probs_desc, gradients_desc, &shape, false);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = ctc_validate_algorithm_limit(
      algorithm, (uint32_t)descriptor->max_label_length);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  struct ctc_workspace_layout layout;
  status = ctc_workspace_layout(
      &shape, (uint32_t)descriptor->max_label_length, 0,
      gradients_desc != NULL, false, &layout);
  if (status == CUDNN_STATUS_SUCCESS)
    *size_in_bytes = layout.bytes;
done:
  return ctc_record(status, "cudnnGetCTCLossWorkspaceSize_v8");
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnCTCLoss(cudnnHandle_t handle,
             const cudnnTensorDescriptor_t probs_desc, const void *probs,
             const int host_labels[], const int host_label_lengths[],
             const int host_input_lengths[], void *costs,
             const cudnnTensorDescriptor_t gradients_desc, void *gradients,
             cudnnCTCLossAlgo_t algorithm,
             cudnnCTCLossDescriptor_t candidate, void *workspace,
             size_t workspace_size_in_bytes) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = nvk_cudnn_pooling_internal_validate_handle(handle);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  cudnnCTCLossDescriptor_t descriptor = NULL;
  status = ctc_validate_descriptor(candidate, &descriptor, true);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  struct ctc_tensor_shape shape;
  status = ctc_validate_tensor_pair(probs_desc, gradients_desc, &shape,
                                    gradients != NULL);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  uint32_t max_label_length = 0;
  uint32_t label_capacity = 0;
  status = ctc_validate_host_labels(
      &shape, host_labels, host_label_lengths, host_input_lengths, algorithm,
      descriptor->max_label_length, &max_label_length, &label_capacity);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  struct ctc_workspace_layout layout;
  status = ctc_workspace_layout(&shape, max_label_length, label_capacity,
                                gradients != NULL, true, &layout);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  /* Validate the complete workspace before forming any interior pointers. */
  if (!workspace) {
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    goto done;
  }
  if (workspace_size_in_bytes < layout.bytes) {
    status = CUDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT;
    goto done;
  }
  status = ctc_device_pointer(workspace, layout.bytes, false, NULL);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  uint8_t *workspace_bytes = workspace;
  uint32_t actual_label_capacity = 0;
  status = ctc_validate_execution_buffers(
      &shape, &layout, probs,
      label_capacity ? workspace : NULL,
      workspace_bytes + layout.label_lengths,
      workspace_bytes + layout.input_lengths, costs, gradients,
      workspace, workspace_size_in_bytes, &actual_label_capacity);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  CUdeviceptr workspace_address = (CUdeviceptr)(uintptr_t)workspace;
  CUresult result = CUDA_SUCCESS;
  if (label_capacity) {
    result = cuMemcpyHtoD_v2(workspace_address + layout.labels,
                             host_labels,
                             (size_t)label_capacity * sizeof(int));
    if (result != CUDA_SUCCESS) {
      status = ctc_map_driver_error(result);
      goto done;
    }
  }
  result = cuMemcpyHtoD_v2(workspace_address + layout.label_lengths,
                           host_label_lengths,
                           (size_t)shape.batch_size * sizeof(int));
  if (result == CUDA_SUCCESS)
    result = cuMemcpyHtoD_v2(workspace_address + layout.input_lengths,
                             host_input_lengths,
                             (size_t)shape.batch_size * sizeof(int));
  if (result != CUDA_SUCCESS) {
    status = ctc_map_driver_error(result);
    goto done;
  }
  status = ctc_launch(
      handle, &shape, descriptor, algorithm, probs,
      label_capacity ? (void *)(uintptr_t)(workspace_address + layout.labels)
                     : NULL,
      (void *)(uintptr_t)(workspace_address + layout.label_lengths),
      (void *)(uintptr_t)(workspace_address + layout.input_lengths), costs,
      gradients, &layout, workspace_size_in_bytes, workspace,
      label_capacity);
done:
  return ctc_record(status, "cudnnCTCLoss");
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnCTCLoss_v8(cudnnHandle_t handle, cudnnCTCLossAlgo_t algorithm,
                cudnnCTCLossDescriptor_t candidate,
                const cudnnTensorDescriptor_t probs_desc, const void *probs,
                const int labels[], const int label_lengths[],
                const int input_lengths[], void *costs,
                const cudnnTensorDescriptor_t gradients_desc,
                void *gradients, size_t workspace_size_in_bytes,
                void *workspace) {
  NVK_CUDNN_API_GUARD();
  cudnnStatus_t status = nvk_cudnn_pooling_internal_validate_handle(handle);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  cudnnCTCLossDescriptor_t descriptor = NULL;
  status = ctc_validate_descriptor(candidate, &descriptor, true);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  struct ctc_tensor_shape shape;
  status = ctc_validate_tensor_pair(probs_desc, gradients_desc, &shape,
                                    gradients != NULL);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = ctc_validate_algorithm_limit(
      algorithm, (uint32_t)descriptor->max_label_length);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  struct ctc_workspace_layout layout;
  status = ctc_workspace_layout(
      &shape, (uint32_t)descriptor->max_label_length, 0,
      gradients != NULL, false, &layout);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  uint32_t label_capacity = 0;
  status = ctc_validate_execution_buffers(
      &shape, &layout, probs, labels, label_lengths, input_lengths, costs,
      gradients, workspace, workspace_size_in_bytes, &label_capacity);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = ctc_launch(handle, &shape, descriptor, algorithm, probs, labels,
                      label_lengths, input_lengths, costs, gradients, &layout,
                      workspace_size_in_bytes, workspace, label_capacity);
done:
  return ctc_record(status, "cudnnCTCLoss_v8");
}
