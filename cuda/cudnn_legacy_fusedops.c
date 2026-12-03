#define _DARWIN_C_SOURCE 1
#include "cuda_subset.h"
#include "cudnn_api_lock.h"
#include "include/cudnn.h"
#include "cudnn_error_internal.h"
#include "kernels/cudnn/bn_finalize_f32_abi.h"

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

#define FUSED_KERNEL_ENV "NVK_CUDNN_BN_FINALIZE_CUBIN"
#define FUSED_DESCRIPTOR_RANK_MAX 5

typedef struct {
  bool is_null;
  cudnnDataType_t data_type;
  int rank;
  int dimensions[FUSED_DESCRIPTOR_RANK_MAX];
  int strides[FUSED_DESCRIPTOR_RANK_MAX];
} FusedTensorDescriptor;

typedef struct FusedModuleCache {
  CUcontext context;
  unsigned long long context_id;
  CUmodule module;
  CUfunction function;
  uint32_t max_grid_x;
  uint32_t max_threads_per_block;
  struct FusedModuleCache *next;
} FusedModuleCache;

struct cudnnFusedOpsConstParamPackStruct {
  cudnnFusedOps_t ops;
  bool bn_mode_is_null;
  cudnnBatchNormMode_t bn_mode;
  FusedTensorDescriptor parameter_desc;
  FusedTensorDescriptor equivalent_desc;
  cudnnFusedOpsPointerPlaceHolder_t scale_placeholder;
  cudnnFusedOpsPointerPlaceHolder_t bias_placeholder;
  cudnnFusedOpsPointerPlaceHolder_t running_mean_placeholder;
  cudnnFusedOpsPointerPlaceHolder_t running_variance_placeholder;
  cudnnFusedOpsPointerPlaceHolder_t equivalent_scale_placeholder;
  cudnnFusedOpsPointerPlaceHolder_t equivalent_bias_placeholder;
  struct cudnnFusedOpsConstParamPackStruct *next;
};

struct cudnnFusedOpsPlanStruct {
  cudnnFusedOps_t ops;
  bool made;
  bool no_outputs;
  uint32_t channels;
  uint32_t parameter_channel_stride;
  uint32_t equivalent_channel_stride;
  cudnnFusedOpsPointerPlaceHolder_t scale_placeholder;
  cudnnFusedOpsPointerPlaceHolder_t bias_placeholder;
  cudnnFusedOpsPointerPlaceHolder_t running_mean_placeholder;
  cudnnFusedOpsPointerPlaceHolder_t running_variance_placeholder;
  cudnnFusedOpsPointerPlaceHolder_t equivalent_scale_placeholder;
  cudnnFusedOpsPointerPlaceHolder_t equivalent_bias_placeholder;
  size_t workspace_size;
  CUcontext context;
  unsigned long long context_id;
  struct cudnnFusedOpsPlanStruct *next;
};

struct cudnnFusedOpsVariantParamPackStruct {
  cudnnFusedOps_t ops;
  void *scale;
  void *bias;
  void *running_mean;
  void *running_variance;
  void *equivalent_scale;
  void *equivalent_bias;
  void *workspace;
  size_t workspace_size;
  double epsilon;
  struct cudnnFusedOpsVariantParamPackStruct *next;
};

typedef struct {
  cudnnFusedOps_t ops;
  bool bn_mode_is_null;
  cudnnBatchNormMode_t bn_mode;
  FusedTensorDescriptor parameter_desc;
  FusedTensorDescriptor equivalent_desc;
  cudnnFusedOpsPointerPlaceHolder_t scale_placeholder;
  cudnnFusedOpsPointerPlaceHolder_t bias_placeholder;
  cudnnFusedOpsPointerPlaceHolder_t running_mean_placeholder;
  cudnnFusedOpsPointerPlaceHolder_t running_variance_placeholder;
  cudnnFusedOpsPointerPlaceHolder_t equivalent_scale_placeholder;
  cudnnFusedOpsPointerPlaceHolder_t equivalent_bias_placeholder;
} FusedConstSnapshot;

typedef struct {
  cudnnFusedOps_t ops;
  void *scale;
  void *bias;
  void *running_mean;
  void *running_variance;
  void *equivalent_scale;
  void *equivalent_bias;
  void *workspace;
  size_t workspace_size;
  double epsilon;
} FusedVariantSnapshot;

static pthread_mutex_t g_fused_ops_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_fused_module_lock = PTHREAD_MUTEX_INITIALIZER;
static cudnnFusedOpsConstParamPack_t g_const_packs;
static cudnnFusedOpsPlan_t g_plans;
static cudnnFusedOpsVariantParamPack_t g_variant_packs;
static FusedModuleCache *g_fused_modules;

static cudnnStatus_t fused_record(const char *operation, cudnnStatus_t status) {
  nvk_cudnn_error_record(status, operation, NULL);
  return status;
}

static bool fused_ops_valid(cudnnFusedOps_t ops) {
  const int value = (int)ops;
  return value >= (int)CUDNN_FUSED_SCALE_BIAS_ACTIVATION_CONV_BNSTATS &&
         value <= (int)CUDNN_FUSED_DACTIVATION_FORK_DBATCHNORM;
}

static cudnnFusedOpsConstParamPack_t
find_const_pack(cudnnFusedOpsConstParamPack_t candidate) {
  for (cudnnFusedOpsConstParamPack_t item = g_const_packs; item;
       item = item->next) {
    if (item == candidate)
      return item;
  }
  return NULL;
}

static cudnnFusedOpsPlan_t find_plan(cudnnFusedOpsPlan_t candidate) {
  for (cudnnFusedOpsPlan_t item = g_plans; item; item = item->next) {
    if (item == candidate)
      return item;
  }
  return NULL;
}

static cudnnFusedOpsVariantParamPack_t
find_variant_pack(cudnnFusedOpsVariantParamPack_t candidate) {
  for (cudnnFusedOpsVariantParamPack_t item = g_variant_packs; item;
       item = item->next) {
    if (item == candidate)
      return item;
  }
  return NULL;
}

static cudnnStatus_t fused_map_driver_error(CUresult result) {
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
    return CUDNN_STATUS_NOT_SUPPORTED_RUNTIME_PREREQUISITE_MISSING;
  case CUDA_ERROR_INVALID_VALUE:
  case CUDA_ERROR_INVALID_HANDLE:
  case CUDA_ERROR_NOT_FOUND:
  case CUDA_ERROR_INVALID_DEVICE:
    return CUDNN_STATUS_BAD_PARAM;
  default:
    return CUDNN_STATUS_EXECUTION_FAILED_CUDA_DRIVER;
  }
}

static bool find_fused_kernel_path(char *path, size_t capacity) {
  const char *override = getenv(FUSED_KERNEL_ENV);
  if (override && *override) {
    const int length = snprintf(path, capacity, "%s", override);
    return length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0;
  }

  Dl_info info;
  char library_path[PATH_MAX];
  if (dladdr((const void *)(uintptr_t)&cudnnFusedOpsExecute, &info) == 0 ||
      !info.dli_fname || strlen(info.dli_fname) >= sizeof(library_path))
    return false;
  memcpy(library_path, info.dli_fname, strlen(info.dli_fname) + 1u);
  char *slash = strrchr(library_path, '/');
  if (!slash)
    return false;
  *slash = '\0';

  static const char *const candidates[] = {
      "../kernels/cudnn/bn_finalize_f32.sm_86.cubin",
      "../../kernels/cudnn/bn_finalize_f32.sm_86.cubin",
      "../cuda/kernels/cudnn/bn_finalize_f32.sm_86.cubin",
      "kernels/cudnn/bn_finalize_f32.sm_86.cubin",
      "../share/nvk-cuda/kernels/cudnn/bn_finalize_f32.sm_86.cubin"};
  for (size_t index = 0; index < sizeof(candidates) / sizeof(candidates[0]);
       ++index) {
    const int length = snprintf(path, capacity, "%s/%s", library_path,
                                candidates[index]);
    if (length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0)
      return true;
  }
  return false;
}

static void discard_destroyed_fused_contexts(void) {
  FusedModuleCache **link = &g_fused_modules;
  while (*link) {
    FusedModuleCache *entry = *link;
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

static cudnnStatus_t ensure_fused_kernel(CUcontext context,
                                         unsigned long long context_id,
                                         CUfunction *function_out,
                                         uint32_t *max_grid_x_out,
                                         uint32_t *max_threads_out) {
  if (!context || !function_out || !max_grid_x_out || !max_threads_out)
    return CUDNN_STATUS_BAD_PARAM;
  *function_out = NULL;
  *max_grid_x_out = 0;
  *max_threads_out = 0;

  pthread_mutex_lock(&g_fused_module_lock);
  discard_destroyed_fused_contexts();
  for (FusedModuleCache *entry = g_fused_modules; entry; entry = entry->next) {
    if (entry->context == context && entry->context_id == context_id) {
      *function_out = entry->function;
      *max_grid_x_out = entry->max_grid_x;
      *max_threads_out = entry->max_threads_per_block;
      pthread_mutex_unlock(&g_fused_module_lock);
      return CUDNN_STATUS_SUCCESS;
    }
  }

  CUdevice device = 0;
  CUresult result = cuCtxGetDevice(&device);
  int major = 0;
  int minor = 0;
  if (result == CUDA_SUCCESS)
    result = cuDeviceGetAttribute(&major,
        CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device);
  if (result == CUDA_SUCCESS)
    result = cuDeviceGetAttribute(&minor,
        CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device);
  if (result != CUDA_SUCCESS) {
    pthread_mutex_unlock(&g_fused_module_lock);
    return fused_map_driver_error(result);
  }
  if (major != 8 || minor < 6) {
    pthread_mutex_unlock(&g_fused_module_lock);
    return CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH;
  }

  int max_grid_x = 0;
  int max_threads = 0;
  result = cuDeviceGetAttribute(&max_grid_x,
      CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, device);
  if (result == CUDA_SUCCESS)
    result = cuDeviceGetAttribute(&max_threads,
        CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, device);
  if (result != CUDA_SUCCESS) {
    pthread_mutex_unlock(&g_fused_module_lock);
    return fused_map_driver_error(result);
  }
  if (max_grid_x <= 0 || max_threads < (int)NVK_CUDNN_BN_FINALIZE_F32_BLOCK_SIZE) {
    pthread_mutex_unlock(&g_fused_module_lock);
    return CUDNN_STATUS_NOT_SUPPORTED;
  }

  char path[PATH_MAX];
  if (!find_fused_kernel_path(path, sizeof(path))) {
    pthread_mutex_unlock(&g_fused_module_lock);
    return CUDNN_STATUS_NOT_SUPPORTED_RUNTIME_PREREQUISITE_MISSING;
  }
  FusedModuleCache *entry = calloc(1, sizeof(*entry));
  if (!entry) {
    pthread_mutex_unlock(&g_fused_module_lock);
    return CUDNN_STATUS_INTERNAL_ERROR_HOST_ALLOCATION_FAILED;
  }
  result = cuModuleLoad(&entry->module, path);
  if (result == CUDA_SUCCESS)
    result = cuModuleGetFunction(&entry->function, entry->module,
                                 NVK_CUDNN_BN_FINALIZE_F32_KERNEL);
  uint32_t parameter_count = 0;
  size_t parameter_offset = 0;
  size_t parameter_size = 0;
  if (result == CUDA_SUCCESS)
    result = nvkCuFunctionGetParameterCount(entry->function, &parameter_count);
  if (result == CUDA_SUCCESS && parameter_count == 1)
    result = cuFuncGetParamInfo(entry->function, 0, &parameter_offset,
                                &parameter_size);
  if (result != CUDA_SUCCESS || parameter_count != 1 || parameter_offset != 0 ||
      parameter_size != sizeof(nvk_cudnn_bn_finalize_f32_params)) {
    if (result == CUDA_SUCCESS)
      result = CUDA_ERROR_INVALID_IMAGE;
    if (entry->module)
      (void)cuModuleUnload(entry->module);
    free(entry);
    pthread_mutex_unlock(&g_fused_module_lock);
    return fused_map_driver_error(result);
  }

  entry->context = context;
  entry->context_id = context_id;
  entry->max_grid_x = (uint32_t)max_grid_x;
  entry->max_threads_per_block = (uint32_t)max_threads;
  entry->next = g_fused_modules;
  g_fused_modules = entry;
  *function_out = entry->function;
  *max_grid_x_out = entry->max_grid_x;
  *max_threads_out = entry->max_threads_per_block;
  pthread_mutex_unlock(&g_fused_module_lock);
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t fused_validate_handle(cudnnHandle_t handle,
                                            cudaStream_t *stream_out,
                                            CUcontext *context_out,
                                            unsigned long long *context_id_out) {
  if (!stream_out || !context_out || !context_id_out)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  *stream_out = NULL;
  *context_out = NULL;
  *context_id_out = 0;
  cudnnStatus_t status = cudnnGetStream(handle, stream_out);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  CUresult result = cuInit(0);
  if (result != CUDA_SUCCESS)
    return fused_map_driver_error(result);
  result = cuCtxGetCurrent(context_out);
  if (result != CUDA_SUCCESS)
    return fused_map_driver_error(result);
  if (!*context_out)
    return CUDNN_STATUS_NOT_INITIALIZED;
  if (*stream_out) {
    CUcontext stream_context = NULL;
    result = cuStreamGetCtx((CUstream)*stream_out, &stream_context);
    if (result != CUDA_SUCCESS)
      return CUDNN_STATUS_BAD_PARAM_STREAM_MISMATCH;
    if (stream_context != *context_out)
      return CUDNN_STATUS_BAD_PARAM_STREAM_MISMATCH;
  }
  result = cuCtxGetId(*context_out, context_id_out);
  return result == CUDA_SUCCESS ? CUDNN_STATUS_SUCCESS
                                : fused_map_driver_error(result);
}

static cudnnStatus_t capture_tensor_descriptor(
    cudnnTensorDescriptor_t descriptor, FusedTensorDescriptor *captured) {
  if (!captured)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  memset(captured, 0, sizeof(*captured));
  if (!descriptor) {
    captured->is_null = true;
    return CUDNN_STATUS_SUCCESS;
  }
  cudnnStatus_t status = cudnnGetTensorNdDescriptor(
      descriptor, FUSED_DESCRIPTOR_RANK_MAX, &captured->data_type,
      &captured->rank, captured->dimensions, captured->strides);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (captured->rank < 4 || captured->rank > FUSED_DESCRIPTOR_RANK_MAX)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  return CUDNN_STATUS_SUCCESS;
}

static bool valid_pointer_placeholder(cudnnFusedOpsPointerPlaceHolder_t value) {
  return value == CUDNN_PTR_NULL || value == CUDNN_PTR_ELEM_ALIGNED ||
         value == CUDNN_PTR_16B_ALIGNED;
}

static cudnnStatus_t set_const_descriptor(
    cudnnTensorDescriptor_t descriptor, FusedTensorDescriptor *destination) {
  return capture_tensor_descriptor(descriptor, destination);
}

static cudnnStatus_t get_const_descriptor(
    const FusedTensorDescriptor *source, void *param, int *is_null) {
  if (!source || !param || !is_null)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  *is_null = source->is_null ? 1 : 0;
  if (source->is_null)
    return CUDNN_STATUS_SUCCESS;
  cudnnTensorDescriptor_t destination = (cudnnTensorDescriptor_t)param;
  return cudnnSetTensorNdDescriptor(destination, source->data_type,
      source->rank, source->dimensions, source->strides);
}

static cudnnStatus_t validate_parameter_tensor(
    const FusedTensorDescriptor *descriptor, uint32_t *channels_out,
    uint32_t *channel_stride_out) {
  if (!descriptor || descriptor->is_null || !channels_out ||
      !channel_stride_out)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  if (descriptor->data_type != CUDNN_DATA_FLOAT)
    return CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
  if (descriptor->rank != 4 && descriptor->rank != 5)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  if (descriptor->dimensions[0] != 1 || descriptor->dimensions[1] <= 0)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  for (int axis = 2; axis < descriptor->rank; ++axis) {
    if (descriptor->dimensions[axis] != 1)
      return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  }
  for (int axis = 0; axis < descriptor->rank; ++axis) {
    if (descriptor->strides[axis] < 0)
      return CUDNN_STATUS_BAD_PARAM;
  }
  if (descriptor->dimensions[1] > 1 && descriptor->strides[1] <= 0)
    return CUDNN_STATUS_BAD_PARAM;
  *channels_out = (uint32_t)descriptor->dimensions[1];
  *channel_stride_out = (uint32_t)descriptor->strides[1];
  return CUDNN_STATUS_SUCCESS;
}

static bool tensor_shapes_equal(const FusedTensorDescriptor *left,
                                const FusedTensorDescriptor *right) {
  if (!left || !right || left->is_null || right->is_null ||
      left->data_type != right->data_type || left->rank != right->rank)
    return false;
  for (int axis = 0; axis < left->rank; ++axis) {
    if (left->dimensions[axis] != right->dimensions[axis])
      return false;
  }
  return true;
}

static cudnnStatus_t validate_placeholder_pointer(
    cudnnFusedOpsPointerPlaceHolder_t placeholder, const void *pointer) {
  if (placeholder == CUDNN_PTR_NULL)
    return pointer ? CUDNN_STATUS_BAD_PARAM : CUDNN_STATUS_SUCCESS;
  if (!pointer)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  const uintptr_t alignment = placeholder == CUDNN_PTR_16B_ALIGNED ? 16u
                              : placeholder == CUDNN_PTR_ELEM_ALIGNED
                                  ? sizeof(float)
                                  : 0u;
  if (!alignment)
    return CUDNN_STATUS_BAD_PARAM;
  return (uintptr_t)pointer % alignment == 0
      ? CUDNN_STATUS_SUCCESS : CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER;
}

static bool get_tensor_span_bytes(uint32_t channels, uint32_t stride,
                                  size_t *bytes_out) {
  if (!bytes_out || channels == 0 || (channels > 1 && stride == 0))
    return false;
  const uint64_t last_element = (uint64_t)(channels - 1u) * stride;
  if (last_element >= SIZE_MAX / sizeof(float))
    return false;
  *bytes_out = (size_t)(last_element + 1u) * sizeof(float);
  return true;
}

static cudnnStatus_t checked_span_for_device_pointer(const void *pointer,
                                                     size_t bytes) {
  if (!pointer || bytes == 0)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  CUdeviceptr base = 0;
  size_t allocation_size = 0;
  const CUdeviceptr address = (CUdeviceptr)(uintptr_t)pointer;
  const CUresult result = cuMemGetAddressRange_v2(&base, &allocation_size,
                                                   address);
  if (result != CUDA_SUCCESS)
    return fused_map_driver_error(result);
  if (address < base)
    return CUDNN_STATUS_BAD_PARAM;
  const uint64_t offset = address - base;
  return offset <= allocation_size && bytes <= allocation_size - (size_t)offset
      ? CUDNN_STATUS_SUCCESS : CUDNN_STATUS_BAD_PARAM;
}

static bool memory_ranges_overlap(const void *first, size_t first_size,
                                  const void *second, size_t second_size) {
  if (!first || !second || !first_size || !second_size)
    return false;
  const uintptr_t first_start = (uintptr_t)first;
  const uintptr_t second_start = (uintptr_t)second;
  if (first_start > UINTPTR_MAX - first_size ||
      second_start > UINTPTR_MAX - second_size)
    return true;
  return first_start < second_start + second_size &&
         second_start < first_start + first_size;
}

static bool const_label_supported(cudnnFusedOpsConstParamLabel_t label) {
  switch (label) {
  case CUDNN_PARAM_BN_MODE:
  case CUDNN_PARAM_BN_SCALEBIAS_MEANVAR_DESC:
  case CUDNN_PARAM_BN_SCALE_PLACEHOLDER:
  case CUDNN_PARAM_BN_BIAS_PLACEHOLDER:
  case CUDNN_PARAM_BN_RUNNING_MEAN_PLACEHOLDER:
  case CUDNN_PARAM_BN_RUNNING_VAR_PLACEHOLDER:
  case CUDNN_PARAM_BN_EQSCALEBIAS_DESC:
  case CUDNN_PARAM_BN_EQSCALE_PLACEHOLDER:
  case CUDNN_PARAM_BN_EQBIAS_PLACEHOLDER:
    return true;
  default:
    return false;
  }
}

static bool variant_pointer_label(cudnnFusedOpsVariantParamLabel_t label) {
  switch (label) {
  case CUDNN_PTR_BN_SCALE:
  case CUDNN_PTR_BN_BIAS:
  case CUDNN_PTR_BN_RUNNING_MEAN:
  case CUDNN_PTR_BN_RUNNING_VAR:
  case CUDNN_PTR_BN_EQSCALE:
  case CUDNN_PTR_BN_EQBIAS:
  case CUDNN_PTR_WORKSPACE:
    return true;
  default:
    return false;
  }
}

static bool variant_label_supported(cudnnFusedOpsVariantParamLabel_t label) {
  return variant_pointer_label(label) ||
         label == CUDNN_SCALAR_SIZE_T_WORKSPACE_SIZE_IN_BYTES ||
         label == CUDNN_SCALAR_DOUBLE_BN_EPSILON;
}

static void snapshot_const_pack(const cudnnFusedOpsConstParamPack_t source,
                                FusedConstSnapshot *snapshot) {
  snapshot->ops = source->ops;
  snapshot->bn_mode_is_null = source->bn_mode_is_null;
  snapshot->bn_mode = source->bn_mode;
  snapshot->parameter_desc = source->parameter_desc;
  snapshot->equivalent_desc = source->equivalent_desc;
  snapshot->scale_placeholder = source->scale_placeholder;
  snapshot->bias_placeholder = source->bias_placeholder;
  snapshot->running_mean_placeholder = source->running_mean_placeholder;
  snapshot->running_variance_placeholder = source->running_variance_placeholder;
  snapshot->equivalent_scale_placeholder = source->equivalent_scale_placeholder;
  snapshot->equivalent_bias_placeholder = source->equivalent_bias_placeholder;
}

static void snapshot_variant_pack(const cudnnFusedOpsVariantParamPack_t source,
                                  FusedVariantSnapshot *snapshot) {
  snapshot->ops = source->ops;
  snapshot->scale = source->scale;
  snapshot->bias = source->bias;
  snapshot->running_mean = source->running_mean;
  snapshot->running_variance = source->running_variance;
  snapshot->equivalent_scale = source->equivalent_scale;
  snapshot->equivalent_bias = source->equivalent_bias;
  snapshot->workspace = source->workspace;
  snapshot->workspace_size = source->workspace_size;
  snapshot->epsilon = source->epsilon;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnCreateFusedOpsConstParamPack(
    cudnnFusedOpsConstParamPack_t *constPack, cudnnFusedOps_t ops) {
  NVK_CUDNN_API_GUARD();
  if (!constPack || !fused_ops_valid(ops))
    return fused_record(__func__, CUDNN_STATUS_BAD_PARAM);
  *constPack = NULL;
  cudnnFusedOpsConstParamPack_t item = calloc(1, sizeof(*item));
  if (!item)
    return fused_record(__func__, CUDNN_STATUS_INTERNAL_ERROR_HOST_ALLOCATION_FAILED);
  item->ops = ops;
  item->bn_mode = CUDNN_BATCHNORM_PER_ACTIVATION;
  item->parameter_desc.is_null = true;
  item->equivalent_desc.is_null = true;
  item->scale_placeholder = CUDNN_PTR_NULL;
  item->bias_placeholder = CUDNN_PTR_NULL;
  item->running_mean_placeholder = CUDNN_PTR_NULL;
  item->running_variance_placeholder = CUDNN_PTR_NULL;
  item->equivalent_scale_placeholder = CUDNN_PTR_NULL;
  item->equivalent_bias_placeholder = CUDNN_PTR_NULL;
  pthread_mutex_lock(&g_fused_ops_lock);
  item->next = g_const_packs;
  g_const_packs = item;
  pthread_mutex_unlock(&g_fused_ops_lock);
  *constPack = item;
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnDestroyFusedOpsConstParamPack(
    cudnnFusedOpsConstParamPack_t candidate) {
  NVK_CUDNN_API_GUARD();
  if (!candidate)
    return CUDNN_STATUS_SUCCESS;
  pthread_mutex_lock(&g_fused_ops_lock);
  cudnnFusedOpsConstParamPack_t item = find_const_pack(candidate);
  if (!item) {
    pthread_mutex_unlock(&g_fused_ops_lock);
    return fused_record(__func__, CUDNN_STATUS_BAD_PARAM);
  }
  cudnnFusedOpsConstParamPack_t *link = &g_const_packs;
  while (*link && *link != item)
    link = &(*link)->next;
  *link = item->next;
  pthread_mutex_unlock(&g_fused_ops_lock);
  free(item);
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSetFusedOpsConstParamPackAttribute(
    cudnnFusedOpsConstParamPack_t candidate,
    cudnnFusedOpsConstParamLabel_t label, const void *param) {
  NVK_CUDNN_API_GUARD();
  if (!candidate)
    return fused_record(__func__, CUDNN_STATUS_BAD_PARAM);
  pthread_mutex_lock(&g_fused_ops_lock);
  cudnnFusedOpsConstParamPack_t pack = find_const_pack(candidate);
  if (!pack) {
    pthread_mutex_unlock(&g_fused_ops_lock);
    return fused_record(__func__, CUDNN_STATUS_BAD_PARAM);
  }
  if (!const_label_supported(label)) {
    pthread_mutex_unlock(&g_fused_ops_lock);
    return fused_record(__func__, CUDNN_STATUS_BAD_PARAM);
  }
  if (pack->ops != CUDNN_FUSED_BN_FINALIZE_STATISTICS_INFERENCE) {
    pthread_mutex_unlock(&g_fused_ops_lock);
    return fused_record(__func__, CUDNN_STATUS_NOT_SUPPORTED);
  }

  cudnnStatus_t status = CUDNN_STATUS_SUCCESS;
  switch (label) {
  case CUDNN_PARAM_BN_MODE:
    if (!param) {
      pack->bn_mode_is_null = true;
      pack->bn_mode = CUDNN_BATCHNORM_PER_ACTIVATION;
    } else {
      cudnnBatchNormMode_t mode;
      memcpy(&mode, param, sizeof(mode));
      if (mode < CUDNN_BATCHNORM_PER_ACTIVATION ||
          mode > CUDNN_BATCHNORM_SPATIAL_PERSISTENT) {
        status = CUDNN_STATUS_BAD_PARAM;
      } else {
        pack->bn_mode = mode;
        pack->bn_mode_is_null = false;
      }
    }
    break;
  case CUDNN_PARAM_BN_SCALEBIAS_MEANVAR_DESC:
    status = set_const_descriptor((cudnnTensorDescriptor_t)param,
                                  &pack->parameter_desc);
    break;
  case CUDNN_PARAM_BN_EQSCALEBIAS_DESC:
    status = set_const_descriptor((cudnnTensorDescriptor_t)param,
                                  &pack->equivalent_desc);
    break;
  case CUDNN_PARAM_BN_SCALE_PLACEHOLDER:
  case CUDNN_PARAM_BN_BIAS_PLACEHOLDER:
  case CUDNN_PARAM_BN_RUNNING_MEAN_PLACEHOLDER:
  case CUDNN_PARAM_BN_RUNNING_VAR_PLACEHOLDER:
  case CUDNN_PARAM_BN_EQSCALE_PLACEHOLDER:
  case CUDNN_PARAM_BN_EQBIAS_PLACEHOLDER: {
    cudnnFusedOpsPointerPlaceHolder_t value = CUDNN_PTR_NULL;
    if (param)
      memcpy(&value, param, sizeof(value));
    if (!valid_pointer_placeholder(value)) {
      status = CUDNN_STATUS_BAD_PARAM;
      break;
    }
    switch (label) {
    case CUDNN_PARAM_BN_SCALE_PLACEHOLDER:
      pack->scale_placeholder = value;
      break;
    case CUDNN_PARAM_BN_BIAS_PLACEHOLDER:
      pack->bias_placeholder = value;
      break;
    case CUDNN_PARAM_BN_RUNNING_MEAN_PLACEHOLDER:
      pack->running_mean_placeholder = value;
      break;
    case CUDNN_PARAM_BN_RUNNING_VAR_PLACEHOLDER:
      pack->running_variance_placeholder = value;
      break;
    case CUDNN_PARAM_BN_EQSCALE_PLACEHOLDER:
      pack->equivalent_scale_placeholder = value;
      break;
    case CUDNN_PARAM_BN_EQBIAS_PLACEHOLDER:
      pack->equivalent_bias_placeholder = value;
      break;
    default:
      break;
    }
    break;
  }
  default:
    status = CUDNN_STATUS_BAD_PARAM;
    break;
  }
  pthread_mutex_unlock(&g_fused_ops_lock);
  return fused_record(__func__, status);
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetFusedOpsConstParamPackAttribute(
    const cudnnFusedOpsConstParamPack_t candidate,
    cudnnFusedOpsConstParamLabel_t label, void *param, int *isNULL) {
  NVK_CUDNN_API_GUARD();
  if (!candidate || !param || !isNULL)
    return fused_record(__func__, CUDNN_STATUS_BAD_PARAM);
  pthread_mutex_lock(&g_fused_ops_lock);
  cudnnFusedOpsConstParamPack_t pack =
      find_const_pack((cudnnFusedOpsConstParamPack_t)candidate);
  if (!pack) {
    pthread_mutex_unlock(&g_fused_ops_lock);
    return fused_record(__func__, CUDNN_STATUS_BAD_PARAM);
  }
  if (!const_label_supported(label)) {
    pthread_mutex_unlock(&g_fused_ops_lock);
    return fused_record(__func__, CUDNN_STATUS_BAD_PARAM);
  }
  if (pack->ops != CUDNN_FUSED_BN_FINALIZE_STATISTICS_INFERENCE) {
    pthread_mutex_unlock(&g_fused_ops_lock);
    return fused_record(__func__, CUDNN_STATUS_NOT_SUPPORTED);
  }

  cudnnStatus_t status = CUDNN_STATUS_SUCCESS;
  *isNULL = 0;
  switch (label) {
  case CUDNN_PARAM_BN_MODE:
    *(cudnnBatchNormMode_t *)param = pack->bn_mode;
    *isNULL = pack->bn_mode_is_null ? 1 : 0;
    break;
  case CUDNN_PARAM_BN_SCALEBIAS_MEANVAR_DESC:
    status = get_const_descriptor(&pack->parameter_desc, param, isNULL);
    break;
  case CUDNN_PARAM_BN_EQSCALEBIAS_DESC:
    status = get_const_descriptor(&pack->equivalent_desc, param, isNULL);
    break;
  case CUDNN_PARAM_BN_SCALE_PLACEHOLDER:
    *(cudnnFusedOpsPointerPlaceHolder_t *)param = pack->scale_placeholder;
    *isNULL = pack->scale_placeholder == CUDNN_PTR_NULL;
    break;
  case CUDNN_PARAM_BN_BIAS_PLACEHOLDER:
    *(cudnnFusedOpsPointerPlaceHolder_t *)param = pack->bias_placeholder;
    *isNULL = pack->bias_placeholder == CUDNN_PTR_NULL;
    break;
  case CUDNN_PARAM_BN_RUNNING_MEAN_PLACEHOLDER:
    *(cudnnFusedOpsPointerPlaceHolder_t *)param =
        pack->running_mean_placeholder;
    *isNULL = pack->running_mean_placeholder == CUDNN_PTR_NULL;
    break;
  case CUDNN_PARAM_BN_RUNNING_VAR_PLACEHOLDER:
    *(cudnnFusedOpsPointerPlaceHolder_t *)param =
        pack->running_variance_placeholder;
    *isNULL = pack->running_variance_placeholder == CUDNN_PTR_NULL;
    break;
  case CUDNN_PARAM_BN_EQSCALE_PLACEHOLDER:
    *(cudnnFusedOpsPointerPlaceHolder_t *)param =
        pack->equivalent_scale_placeholder;
    *isNULL = pack->equivalent_scale_placeholder == CUDNN_PTR_NULL;
    break;
  case CUDNN_PARAM_BN_EQBIAS_PLACEHOLDER:
    *(cudnnFusedOpsPointerPlaceHolder_t *)param =
        pack->equivalent_bias_placeholder;
    *isNULL = pack->equivalent_bias_placeholder == CUDNN_PTR_NULL;
    break;
  default:
    status = CUDNN_STATUS_BAD_PARAM;
    break;
  }
  pthread_mutex_unlock(&g_fused_ops_lock);
  return fused_record(__func__, status);
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnCreateFusedOpsPlan(
    cudnnFusedOpsPlan_t *plan, cudnnFusedOps_t ops) {
  NVK_CUDNN_API_GUARD();
  if (!plan || !fused_ops_valid(ops))
    return fused_record(__func__, CUDNN_STATUS_BAD_PARAM);
  *plan = NULL;
  cudnnFusedOpsPlan_t item = calloc(1, sizeof(*item));
  if (!item)
    return fused_record(__func__, CUDNN_STATUS_INTERNAL_ERROR_HOST_ALLOCATION_FAILED);
  item->ops = ops;
  pthread_mutex_lock(&g_fused_ops_lock);
  item->next = g_plans;
  g_plans = item;
  pthread_mutex_unlock(&g_fused_ops_lock);
  *plan = item;
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnDestroyFusedOpsPlan(
    cudnnFusedOpsPlan_t candidate) {
  NVK_CUDNN_API_GUARD();
  if (!candidate)
    return CUDNN_STATUS_SUCCESS;
  pthread_mutex_lock(&g_fused_ops_lock);
  cudnnFusedOpsPlan_t item = find_plan(candidate);
  if (!item) {
    pthread_mutex_unlock(&g_fused_ops_lock);
    return fused_record(__func__, CUDNN_STATUS_BAD_PARAM);
  }
  cudnnFusedOpsPlan_t *link = &g_plans;
  while (*link && *link != item)
    link = &(*link)->next;
  *link = item->next;
  pthread_mutex_unlock(&g_fused_ops_lock);
  free(item);
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnMakeFusedOpsPlan(
    cudnnHandle_t handle, cudnnFusedOpsPlan_t candidate,
    const cudnnFusedOpsConstParamPack_t const_candidate,
    size_t *workspaceSizeInBytes) {
  NVK_CUDNN_API_GUARD();
  if (!handle || !candidate || !const_candidate || !workspaceSizeInBytes)
    return fused_record(__func__, CUDNN_STATUS_BAD_PARAM);
  *workspaceSizeInBytes = 0;

  FusedConstSnapshot constants;
  cudnnFusedOpsPlan_t plan;
  pthread_mutex_lock(&g_fused_ops_lock);
  plan = find_plan(candidate);
  cudnnFusedOpsConstParamPack_t const_pack =
      find_const_pack((cudnnFusedOpsConstParamPack_t)const_candidate);
  if (!plan || !const_pack) {
    pthread_mutex_unlock(&g_fused_ops_lock);
    return fused_record(__func__, CUDNN_STATUS_BAD_PARAM);
  }
  if (plan->ops != const_pack->ops) {
    pthread_mutex_unlock(&g_fused_ops_lock);
    return fused_record(__func__, CUDNN_STATUS_BAD_PARAM);
  }
  snapshot_const_pack(const_pack, &constants);
  pthread_mutex_unlock(&g_fused_ops_lock);

  if (constants.ops != CUDNN_FUSED_BN_FINALIZE_STATISTICS_INFERENCE)
    return fused_record(__func__, CUDNN_STATUS_NOT_SUPPORTED);
  if (constants.bn_mode_is_null)
    return fused_record(__func__, CUDNN_STATUS_BAD_PARAM);
  if (constants.bn_mode != CUDNN_BATCHNORM_SPATIAL &&
      constants.bn_mode != CUDNN_BATCHNORM_SPATIAL_PERSISTENT)
    return fused_record(__func__, CUDNN_STATUS_NOT_SUPPORTED);

  const bool need_scale =
      constants.equivalent_scale_placeholder != CUDNN_PTR_NULL;
  const bool need_bias =
      constants.equivalent_bias_placeholder != CUDNN_PTR_NULL;
  if (!need_scale && !need_bias) {
    cudaStream_t stream;
    CUcontext context;
    unsigned long long context_id;
    cudnnStatus_t status = fused_validate_handle(handle, &stream, &context,
                                                  &context_id);
    if (status != CUDNN_STATUS_SUCCESS)
      return fused_record(__func__, status);
    pthread_mutex_lock(&g_fused_ops_lock);
    plan = find_plan(candidate);
    if (!plan) {
      pthread_mutex_unlock(&g_fused_ops_lock);
      return fused_record(__func__, CUDNN_STATUS_BAD_PARAM);
    }
    plan->made = true;
    plan->no_outputs = true;
    plan->channels = 0;
    plan->workspace_size = 0;
    plan->context = context;
    plan->context_id = context_id;
    plan->scale_placeholder = constants.scale_placeholder;
    plan->bias_placeholder = constants.bias_placeholder;
    plan->running_mean_placeholder = constants.running_mean_placeholder;
    plan->running_variance_placeholder =
        constants.running_variance_placeholder;
    plan->equivalent_scale_placeholder =
        constants.equivalent_scale_placeholder;
    plan->equivalent_bias_placeholder =
        constants.equivalent_bias_placeholder;
    pthread_mutex_unlock(&g_fused_ops_lock);
    return CUDNN_STATUS_SUCCESS;
  }

  if (constants.scale_placeholder == CUDNN_PTR_NULL ||
      constants.bias_placeholder == CUDNN_PTR_NULL ||
      constants.running_mean_placeholder == CUDNN_PTR_NULL ||
      constants.running_variance_placeholder == CUDNN_PTR_NULL)
    return fused_record(__func__, CUDNN_STATUS_BAD_PARAM);
  if ((need_scale || need_bias) && constants.equivalent_desc.is_null)
    return fused_record(__func__, CUDNN_STATUS_BAD_PARAM);

  uint32_t channels = 0;
  uint32_t parameter_stride = 0;
  uint32_t equivalent_channels = 0;
  uint32_t equivalent_stride = 0;
  cudnnStatus_t status = validate_parameter_tensor(
      &constants.parameter_desc, &channels, &parameter_stride);
  if (status == CUDNN_STATUS_SUCCESS)
    status = validate_parameter_tensor(&constants.equivalent_desc,
        &equivalent_channels, &equivalent_stride);
  if (status != CUDNN_STATUS_SUCCESS)
    return fused_record(__func__, status);
  if (!tensor_shapes_equal(&constants.parameter_desc,
                           &constants.equivalent_desc) ||
      channels != equivalent_channels)
    return fused_record(__func__, CUDNN_STATUS_BAD_PARAM_SHAPE_MISMATCH);

  cudaStream_t stream;
  CUcontext context;
  unsigned long long context_id;
  status = fused_validate_handle(handle, &stream, &context, &context_id);
  if (status != CUDNN_STATUS_SUCCESS)
    return fused_record(__func__, status);
  CUfunction function = NULL;
  uint32_t max_grid_x = 0;
  uint32_t max_threads = 0;
  status = ensure_fused_kernel(context, context_id, &function, &max_grid_x,
                               &max_threads);
  if (status != CUDNN_STATUS_SUCCESS)
    return fused_record(__func__, status);
  const uint64_t blocks = ((uint64_t)channels +
      NVK_CUDNN_BN_FINALIZE_F32_BLOCK_SIZE - 1u) /
      NVK_CUDNN_BN_FINALIZE_F32_BLOCK_SIZE;
  if (!function || max_threads < NVK_CUDNN_BN_FINALIZE_F32_BLOCK_SIZE ||
      blocks == 0 || blocks > max_grid_x)
    return fused_record(__func__, CUDNN_STATUS_NOT_SUPPORTED_SHAPE);

  pthread_mutex_lock(&g_fused_ops_lock);
  plan = find_plan(candidate);
  if (!plan) {
    pthread_mutex_unlock(&g_fused_ops_lock);
    return fused_record(__func__, CUDNN_STATUS_BAD_PARAM);
  }
  plan->made = true;
  plan->no_outputs = false;
  plan->channels = channels;
  plan->parameter_channel_stride = parameter_stride;
  plan->equivalent_channel_stride = equivalent_stride;
  plan->workspace_size = 0;
  plan->context = context;
  plan->context_id = context_id;
  plan->scale_placeholder = constants.scale_placeholder;
  plan->bias_placeholder = constants.bias_placeholder;
  plan->running_mean_placeholder = constants.running_mean_placeholder;
  plan->running_variance_placeholder =
      constants.running_variance_placeholder;
  plan->equivalent_scale_placeholder =
      constants.equivalent_scale_placeholder;
  plan->equivalent_bias_placeholder =
      constants.equivalent_bias_placeholder;
  pthread_mutex_unlock(&g_fused_ops_lock);
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnCreateFusedOpsVariantParamPack(
    cudnnFusedOpsVariantParamPack_t *varPack, cudnnFusedOps_t ops) {
  NVK_CUDNN_API_GUARD();
  if (!varPack || !fused_ops_valid(ops))
    return fused_record(__func__, CUDNN_STATUS_BAD_PARAM);
  *varPack = NULL;
  cudnnFusedOpsVariantParamPack_t item = calloc(1, sizeof(*item));
  if (!item)
    return fused_record(__func__, CUDNN_STATUS_INTERNAL_ERROR_HOST_ALLOCATION_FAILED);
  item->ops = ops;
  pthread_mutex_lock(&g_fused_ops_lock);
  item->next = g_variant_packs;
  g_variant_packs = item;
  pthread_mutex_unlock(&g_fused_ops_lock);
  *varPack = item;
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnDestroyFusedOpsVariantParamPack(
    cudnnFusedOpsVariantParamPack_t candidate) {
  NVK_CUDNN_API_GUARD();
  if (!candidate)
    return CUDNN_STATUS_SUCCESS;
  pthread_mutex_lock(&g_fused_ops_lock);
  cudnnFusedOpsVariantParamPack_t item = find_variant_pack(candidate);
  if (!item) {
    pthread_mutex_unlock(&g_fused_ops_lock);
    return fused_record(__func__, CUDNN_STATUS_BAD_PARAM);
  }
  cudnnFusedOpsVariantParamPack_t *link = &g_variant_packs;
  while (*link && *link != item)
    link = &(*link)->next;
  *link = item->next;
  pthread_mutex_unlock(&g_fused_ops_lock);
  free(item);
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnSetFusedOpsVariantParamPackAttribute(
    cudnnFusedOpsVariantParamPack_t candidate,
    cudnnFusedOpsVariantParamLabel_t label, void *ptr) {
  NVK_CUDNN_API_GUARD();
  if (!candidate)
    return fused_record(__func__, CUDNN_STATUS_BAD_PARAM);
  pthread_mutex_lock(&g_fused_ops_lock);
  cudnnFusedOpsVariantParamPack_t pack = find_variant_pack(candidate);
  if (!pack) {
    pthread_mutex_unlock(&g_fused_ops_lock);
    return fused_record(__func__, CUDNN_STATUS_BAD_PARAM);
  }
  if (!variant_label_supported(label)) {
    pthread_mutex_unlock(&g_fused_ops_lock);
    return fused_record(__func__, CUDNN_STATUS_BAD_PARAM);
  }
  if (pack->ops != CUDNN_FUSED_BN_FINALIZE_STATISTICS_INFERENCE) {
    pthread_mutex_unlock(&g_fused_ops_lock);
    return fused_record(__func__, CUDNN_STATUS_NOT_SUPPORTED);
  }
  cudnnStatus_t status = CUDNN_STATUS_SUCCESS;
  if (variant_pointer_label(label)) {
    switch (label) {
    case CUDNN_PTR_BN_SCALE: pack->scale = ptr; break;
    case CUDNN_PTR_BN_BIAS: pack->bias = ptr; break;
    case CUDNN_PTR_BN_RUNNING_MEAN: pack->running_mean = ptr; break;
    case CUDNN_PTR_BN_RUNNING_VAR: pack->running_variance = ptr; break;
    case CUDNN_PTR_BN_EQSCALE: pack->equivalent_scale = ptr; break;
    case CUDNN_PTR_BN_EQBIAS: pack->equivalent_bias = ptr; break;
    case CUDNN_PTR_WORKSPACE: pack->workspace = ptr; break;
    default: status = CUDNN_STATUS_BAD_PARAM; break;
    }
  } else if (label == CUDNN_SCALAR_SIZE_T_WORKSPACE_SIZE_IN_BYTES) {
    if (!ptr)
      status = CUDNN_STATUS_BAD_PARAM;
    else
      memcpy(&pack->workspace_size, ptr, sizeof(pack->workspace_size));
  } else if (label == CUDNN_SCALAR_DOUBLE_BN_EPSILON) {
    if (!ptr) {
      status = CUDNN_STATUS_BAD_PARAM;
    } else {
      double epsilon;
      memcpy(&epsilon, ptr, sizeof(epsilon));
      if (!(epsilon >= CUDNN_BN_MIN_EPSILON)) {
        status = CUDNN_STATUS_BAD_PARAM;
      } else {
        pack->epsilon = epsilon;
      }
    }
  } else {
    status = CUDNN_STATUS_BAD_PARAM;
  }
  pthread_mutex_unlock(&g_fused_ops_lock);
  return fused_record(__func__, status);
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnGetFusedOpsVariantParamPackAttribute(
    const cudnnFusedOpsVariantParamPack_t candidate,
    cudnnFusedOpsVariantParamLabel_t label, void *ptr) {
  NVK_CUDNN_API_GUARD();
  if (!candidate || !ptr)
    return fused_record(__func__, CUDNN_STATUS_BAD_PARAM);
  pthread_mutex_lock(&g_fused_ops_lock);
  cudnnFusedOpsVariantParamPack_t pack =
      find_variant_pack((cudnnFusedOpsVariantParamPack_t)candidate);
  if (!pack) {
    pthread_mutex_unlock(&g_fused_ops_lock);
    return fused_record(__func__, CUDNN_STATUS_BAD_PARAM);
  }
  if (!variant_label_supported(label)) {
    pthread_mutex_unlock(&g_fused_ops_lock);
    return fused_record(__func__, CUDNN_STATUS_BAD_PARAM);
  }
  if (pack->ops != CUDNN_FUSED_BN_FINALIZE_STATISTICS_INFERENCE) {
    pthread_mutex_unlock(&g_fused_ops_lock);
    return fused_record(__func__, CUDNN_STATUS_NOT_SUPPORTED);
  }
  switch (label) {
  case CUDNN_PTR_BN_SCALE: *(void **)ptr = pack->scale; break;
  case CUDNN_PTR_BN_BIAS: *(void **)ptr = pack->bias; break;
  case CUDNN_PTR_BN_RUNNING_MEAN: *(void **)ptr = pack->running_mean; break;
  case CUDNN_PTR_BN_RUNNING_VAR: *(void **)ptr = pack->running_variance; break;
  case CUDNN_PTR_BN_EQSCALE: *(void **)ptr = pack->equivalent_scale; break;
  case CUDNN_PTR_BN_EQBIAS: *(void **)ptr = pack->equivalent_bias; break;
  case CUDNN_PTR_WORKSPACE: *(void **)ptr = pack->workspace; break;
  case CUDNN_SCALAR_SIZE_T_WORKSPACE_SIZE_IN_BYTES:
    memcpy(ptr, &pack->workspace_size, sizeof(pack->workspace_size));
    break;
  case CUDNN_SCALAR_DOUBLE_BN_EPSILON:
    memcpy(ptr, &pack->epsilon, sizeof(pack->epsilon));
    break;
  default:
    pthread_mutex_unlock(&g_fused_ops_lock);
    return fused_record(__func__, CUDNN_STATUS_BAD_PARAM);
  }
  pthread_mutex_unlock(&g_fused_ops_lock);
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t validate_variant_pointers(
    const cudnnFusedOpsPlan_t plan, const FusedVariantSnapshot *variant) {
  const cudnnFusedOpsPointerPlaceHolder_t placeholders[] = {
      plan->scale_placeholder, plan->bias_placeholder,
      plan->running_mean_placeholder, plan->running_variance_placeholder,
      plan->equivalent_scale_placeholder, plan->equivalent_bias_placeholder};
  const void *pointers[] = {variant->scale, variant->bias,
      variant->running_mean, variant->running_variance,
      variant->equivalent_scale, variant->equivalent_bias};
  for (size_t index = 0; index < sizeof(placeholders) / sizeof(placeholders[0]);
       ++index) {
    cudnnStatus_t pointer_status =
        validate_placeholder_pointer(placeholders[index], pointers[index]);
    if (pointer_status != CUDNN_STATUS_SUCCESS)
      return pointer_status;
  }
  if (!(variant->epsilon >= CUDNN_BN_MIN_EPSILON))
    return CUDNN_STATUS_BAD_PARAM;
  if (variant->workspace_size < plan->workspace_size)
    return CUDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT;

  if (plan->no_outputs)
    return CUDNN_STATUS_SUCCESS;

  size_t parameter_span = 0;
  size_t equivalent_span = 0;
  if (!get_tensor_span_bytes(plan->channels, plan->parameter_channel_stride,
                             &parameter_span) ||
      !get_tensor_span_bytes(plan->channels, plan->equivalent_channel_stride,
                             &equivalent_span))
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  const void *inputs[] = {variant->scale, variant->bias,
                          variant->running_mean, variant->running_variance};
  const void *outputs[] = {variant->equivalent_scale,
                           variant->equivalent_bias};
  const bool output_enabled[] = {
      plan->equivalent_scale_placeholder != CUDNN_PTR_NULL,
      plan->equivalent_bias_placeholder != CUDNN_PTR_NULL};
  for (size_t input = 0; input < 4; ++input) {
    cudnnStatus_t pointer_status =
        checked_span_for_device_pointer(inputs[input], parameter_span);
    if (pointer_status != CUDNN_STATUS_SUCCESS)
      return pointer_status;
  }
  for (size_t output = 0; output < 2; ++output) {
    if (!output_enabled[output])
      continue;
    cudnnStatus_t pointer_status =
        checked_span_for_device_pointer(outputs[output], equivalent_span);
    if (pointer_status != CUDNN_STATUS_SUCCESS)
      return pointer_status;
    for (size_t input = 0; input < 4; ++input) {
      if (memory_ranges_overlap(outputs[output], equivalent_span, inputs[input],
                                parameter_span))
        return CUDNN_STATUS_BAD_PARAM;
    }
  }
  if (output_enabled[0] && output_enabled[1] &&
      memory_ranges_overlap(outputs[0], equivalent_span, outputs[1],
                            equivalent_span))
    return CUDNN_STATUS_BAD_PARAM;
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI cudnnFusedOpsExecute(
    cudnnHandle_t handle, const cudnnFusedOpsPlan_t plan_candidate,
    cudnnFusedOpsVariantParamPack_t variant_candidate) {
  NVK_CUDNN_API_GUARD();
  if (!handle || !plan_candidate || !variant_candidate)
    return fused_record(__func__, CUDNN_STATUS_BAD_PARAM);
  FusedVariantSnapshot variant;
  struct cudnnFusedOpsPlanStruct plan_snapshot;
  pthread_mutex_lock(&g_fused_ops_lock);
  cudnnFusedOpsPlan_t plan = find_plan((cudnnFusedOpsPlan_t)plan_candidate);
  cudnnFusedOpsVariantParamPack_t variant_pack =
      find_variant_pack(variant_candidate);
  if (!plan || !variant_pack) {
    pthread_mutex_unlock(&g_fused_ops_lock);
    return fused_record(__func__, CUDNN_STATUS_BAD_PARAM);
  }
  if (!plan->made || plan->ops != variant_pack->ops) {
    pthread_mutex_unlock(&g_fused_ops_lock);
    return fused_record(__func__, CUDNN_STATUS_BAD_PARAM_NOT_FINALIZED);
  }
  plan_snapshot = *plan;
  snapshot_variant_pack(variant_pack, &variant);
  pthread_mutex_unlock(&g_fused_ops_lock);

  if (plan_snapshot.ops != CUDNN_FUSED_BN_FINALIZE_STATISTICS_INFERENCE)
    return fused_record(__func__, CUDNN_STATUS_NOT_SUPPORTED);
  cudnnStatus_t status = validate_variant_pointers(&plan_snapshot, &variant);
  if (status != CUDNN_STATUS_SUCCESS)
    return fused_record(__func__, status);

  cudaStream_t stream;
  CUcontext context;
  unsigned long long context_id;
  status = fused_validate_handle(handle, &stream, &context, &context_id);
  if (status != CUDNN_STATUS_SUCCESS)
    return fused_record(__func__, status);
  if (context != plan_snapshot.context ||
      context_id != plan_snapshot.context_id)
    return fused_record(__func__, CUDNN_STATUS_BAD_PARAM_STREAM_MISMATCH);
  if (plan_snapshot.no_outputs)
    return CUDNN_STATUS_SUCCESS;

  CUfunction function = NULL;
  uint32_t max_grid_x = 0;
  uint32_t max_threads = 0;
  status = ensure_fused_kernel(context, context_id, &function, &max_grid_x,
                               &max_threads);
  if (status != CUDNN_STATUS_SUCCESS)
    return fused_record(__func__, status);
  const uint64_t blocks = ((uint64_t)plan_snapshot.channels +
      NVK_CUDNN_BN_FINALIZE_F32_BLOCK_SIZE - 1u) /
      NVK_CUDNN_BN_FINALIZE_F32_BLOCK_SIZE;
  if (!function || max_threads < NVK_CUDNN_BN_FINALIZE_F32_BLOCK_SIZE ||
      blocks == 0 || blocks > max_grid_x)
    return fused_record(__func__, CUDNN_STATUS_NOT_SUPPORTED_SHAPE);

  nvk_cudnn_bn_finalize_f32_params params = {
      .scale = (uintptr_t)variant.scale,
      .bias = (uintptr_t)variant.bias,
      .running_mean = (uintptr_t)variant.running_mean,
      .running_variance = (uintptr_t)variant.running_variance,
      .equivalent_scale = (uintptr_t)variant.equivalent_scale,
      .equivalent_bias = (uintptr_t)variant.equivalent_bias,
      .channels = plan_snapshot.channels,
      .parameter_channel_stride = plan_snapshot.parameter_channel_stride,
      .equivalent_channel_stride = plan_snapshot.equivalent_channel_stride,
      .epsilon = (float)variant.epsilon};
  void *arguments[] = {&params};
  CUresult result = cuLaunchKernel(function, (unsigned int)blocks, 1, 1,
      NVK_CUDNN_BN_FINALIZE_F32_BLOCK_SIZE, 1, 1, 0, (CUstream)stream,
      arguments, NULL);
  return fused_record(__func__, fused_map_driver_error(result));
}
