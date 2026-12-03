#define _DARWIN_C_SOURCE 1
#include "cuda_subset.h"
#include "include/cudnn.h"
#include "cudnn_error_internal.h"
#include "cudnn_pooling_internal.h"
#include "cudnn_rnn_tanh_training_internal.h"
#include "kernels/cudnn/rnn_lstm_f32_abi.h"
#include "kernels/cudnn/rnn_tanh_f32_abi.h"
#include "kernels/cudnn/rnn_tanh_training_f32_abi.h"

#include <dlfcn.h>
#include <limits.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define NVK_CUDNN_RNN_KERNEL_ENV "NVK_CUDNN_RNN_LSTM_F32_CUBIN"
#define NVK_CUDNN_RNN_TANH_KERNEL_ENV "NVK_CUDNN_RNN_TANH_F32_CUBIN"
#define NVK_CUDNN_RNN_MAX_ELEMENTS UINT64_C(0x80000000)

struct rnn_module_cache {
  CUcontext context;
  unsigned long long context_id;
  CUmodule module;
  CUfunction init;
  CUfunction step;
  CUfunction init_reserve;
  uint32_t max_grid_x;
  uint32_t max_threads_per_block;
  struct rnn_module_cache *next;
};

struct rnn_tanh_module_cache {
  CUcontext context;
  unsigned long long context_id;
  CUmodule module;
  CUfunction init;
  CUfunction step;
  CUfunction training_init;
  CUfunction training_lengths;
  CUfunction training_lengths_full;
  CUfunction training_step;
  CUfunction backward_delta;
  CUfunction backward_dx;
  CUfunction backward_dhx;
  CUfunction backward_weights;
  bool training_kernels_loaded;
  uint32_t max_grid_x;
  uint32_t max_threads_per_block;
  struct rnn_tanh_module_cache *next;
};

struct rnn_descriptor_info {
  cudnnRNNAlgo_t algo;
  cudnnRNNMode_t cell_mode;
  cudnnRNNBiasMode_t bias_mode;
  cudnnDirectionMode_t direction_mode;
  cudnnRNNInputMode_t input_mode;
  cudnnDataType_t data_type;
  cudnnDataType_t math_precision;
  cudnnMathType_t math_type;
  int32_t input_size;
  int32_t hidden_size;
  int32_t projection_size;
  int32_t num_layers;
  cudnnDropoutDescriptor_t dropout_desc;
  uint32_t aux_flags;
  cudnnRNNClipMode_t clip_mode;
  double left_clip;
  double right_clip;
};

struct rnn_data_info {
  cudnnDataType_t data_type;
  cudnnRNNDataLayout_t layout;
  int max_sequence_length;
  int batch_size;
  int vector_size;
  int *sequence_lengths;
  float padding_fill;
};

struct rnn_state_info {
  uint32_t batch_stride;
  uint32_t hidden_stride;
  size_t span_bytes;
};

static pthread_mutex_t g_rnn_module_lock = PTHREAD_MUTEX_INITIALIZER;
static struct rnn_module_cache *g_rnn_modules;
static pthread_mutex_t g_rnn_tanh_module_lock = PTHREAD_MUTEX_INITIALIZER;
static struct rnn_tanh_module_cache *g_rnn_tanh_modules;

static cudnnStatus_t rnn_record(cudnnStatus_t status, const char *operation) {
  nvk_cudnn_error_record(status, operation, NULL);
  return status;
}

static cudnnStatus_t rnn_map_driver_error(CUresult result) {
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

static void rnn_discard_destroyed_contexts(void) {
  struct rnn_module_cache **link = &g_rnn_modules;
  while (*link) {
    struct rnn_module_cache *entry = *link;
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

static bool rnn_find_kernel_path(char *path, size_t capacity) {
  const char *override = getenv(NVK_CUDNN_RNN_KERNEL_ENV);
  if (override && *override) {
    const int length = snprintf(path, capacity, "%s", override);
    return length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0;
  }

  Dl_info info;
  if (dladdr((const void *)(uintptr_t)cudnnRNNForward, &info) == 0 ||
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
      "../kernels/cudnn/rnn_lstm_f32.sm_86.cubin",
      "../../kernels/cudnn/rnn_lstm_f32.sm_86.cubin",
      "../cuda/kernels/cudnn/rnn_lstm_f32.sm_86.cubin",
      "kernels/cudnn/rnn_lstm_f32.sm_86.cubin",
      "../share/nvk-cuda/kernels/cudnn/rnn_lstm_f32.sm_86.cubin"};
  for (size_t index = 0; index < sizeof(candidates) / sizeof(candidates[0]);
       ++index) {
    const int length = snprintf(path, capacity, "%s/%s", library_path,
                                candidates[index]);
    if (length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0)
      return true;
  }
  return false;
}

static bool rnn_find_tanh_kernel_path(char *path, size_t capacity) {
  const char *override = getenv(NVK_CUDNN_RNN_TANH_KERNEL_ENV);
  if (override && *override) {
    const int length = snprintf(path, capacity, "%s", override);
    return length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0;
  }

  Dl_info info;
  if (dladdr((const void *)(uintptr_t)cudnnRNNForward, &info) == 0 ||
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
      "../kernels/cudnn/rnn_tanh_f32.sm_86.cubin",
      "../../kernels/cudnn/rnn_tanh_f32.sm_86.cubin",
      "../cuda/kernels/cudnn/rnn_tanh_f32.sm_86.cubin",
      "kernels/cudnn/rnn_tanh_f32.sm_86.cubin",
      "../share/nvk-cuda/kernels/cudnn/rnn_tanh_f32.sm_86.cubin"};
  for (size_t index = 0; index < sizeof(candidates) / sizeof(candidates[0]);
       ++index) {
    const int length = snprintf(path, capacity, "%s/%s", library_path,
                                candidates[index]);
    if (length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0)
      return true;
  }
  return false;
}

static cudnnStatus_t rnn_validate_kernel_abi(CUfunction function,
                                             size_t expected_size) {
  uint32_t parameter_count = 0;
  size_t parameter_offset = 0;
  size_t parameter_size = 0;
  CUresult result = nvkCuFunctionGetParameterCount(function, &parameter_count);
  if (result == CUDA_SUCCESS && parameter_count == 1)
    result = cuFuncGetParamInfo(function, 0, &parameter_offset,
                                &parameter_size);
  if (result != CUDA_SUCCESS)
    return rnn_map_driver_error(result);
  if (parameter_count != 1 || parameter_offset != 0 ||
      parameter_size != expected_size)
    return CUDNN_STATUS_NOT_SUPPORTED_ARCH_MISMATCH;
  return CUDNN_STATUS_SUCCESS;
}

static void rnn_tanh_discard_destroyed_contexts(void) {
  struct rnn_tanh_module_cache **link = &g_rnn_tanh_modules;
  while (*link) {
    struct rnn_tanh_module_cache *entry = *link;
    unsigned long long live_id = 0;
    CUresult result = cuCtxGetId(entry->context, &live_id);
    if (result == CUDA_ERROR_INVALID_CONTEXT ||
        result == CUDA_ERROR_INVALID_HANDLE ||
        (result == CUDA_SUCCESS && live_id != entry->context_id)) {
      *link = entry->next;
      (void)cuModuleUnload(entry->module);
      free(entry);
      continue;
    }
    link = &entry->next;
  }
}

static cudnnStatus_t rnn_tanh_ensure_kernels(
    struct rnn_tanh_module_cache **cache_out) {
  if (!cache_out)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  *cache_out = NULL;

  CUcontext context = NULL;
  CUresult result = cuCtxGetCurrent(&context);
  if (result != CUDA_SUCCESS)
    return rnn_map_driver_error(result);
  if (!context)
    return CUDNN_STATUS_NOT_INITIALIZED;
  unsigned long long context_id = 0;
  result = cuCtxGetId(context, &context_id);
  if (result != CUDA_SUCCESS)
    return rnn_map_driver_error(result);

  pthread_mutex_lock(&g_rnn_tanh_module_lock);
  rnn_tanh_discard_destroyed_contexts();
  for (struct rnn_tanh_module_cache *entry = g_rnn_tanh_modules; entry;
       entry = entry->next) {
    if (entry->context == context && entry->context_id == context_id) {
      *cache_out = entry;
      pthread_mutex_unlock(&g_rnn_tanh_module_lock);
      return CUDNN_STATUS_SUCCESS;
    }
  }

  char path[PATH_MAX];
  if (!rnn_find_tanh_kernel_path(path, sizeof(path))) {
    pthread_mutex_unlock(&g_rnn_tanh_module_lock);
    return CUDNN_STATUS_NOT_SUPPORTED_RUNTIME_PREREQUISITE_MISSING;
  }
  struct rnn_tanh_module_cache *entry = calloc(1, sizeof(*entry));
  if (!entry) {
    pthread_mutex_unlock(&g_rnn_tanh_module_lock);
    return CUDNN_STATUS_ALLOC_FAILED;
  }
  result = cuModuleLoad(&entry->module, path);
  if (result == CUDA_SUCCESS)
    result = cuModuleGetFunction(&entry->init, entry->module,
                                 NVK_CUDNN_RNN_TANH_F32_KERNEL_INIT);
  if (result == CUDA_SUCCESS)
    result = cuModuleGetFunction(&entry->step, entry->module,
                                 NVK_CUDNN_RNN_TANH_F32_KERNEL_STEP);
  if (result != CUDA_SUCCESS) {
    if (entry->module)
      (void)cuModuleUnload(entry->module);
    free(entry);
    pthread_mutex_unlock(&g_rnn_tanh_module_lock);
    return rnn_map_driver_error(result);
  }
  cudnnStatus_t status = rnn_validate_kernel_abi(
      entry->init, sizeof(nvk_cudnn_rnn_tanh_init_f32_params));
  if (status == CUDNN_STATUS_SUCCESS)
    status = rnn_validate_kernel_abi(
        entry->step, sizeof(nvk_cudnn_rnn_tanh_step_f32_params));
  if (status != CUDNN_STATUS_SUCCESS) {
    (void)cuModuleUnload(entry->module);
    free(entry);
    pthread_mutex_unlock(&g_rnn_tanh_module_lock);
    return status;
  }

  CUdevice device = 0;
  int max_grid_x = 0;
  int max_threads_per_block = 0;
  result = cuCtxGetDevice(&device);
  if (result == CUDA_SUCCESS)
    result = cuDeviceGetAttribute(&max_grid_x,
                                  CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, device);
  if (result == CUDA_SUCCESS)
    result = cuDeviceGetAttribute(&max_threads_per_block,
                                  CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                                  device);
  if (result != CUDA_SUCCESS || max_grid_x <= 0 ||
      max_threads_per_block <
          (int)NVK_CUDNN_RNN_TANH_F32_BLOCK_SIZE) {
    if (entry->module)
      (void)cuModuleUnload(entry->module);
    free(entry);
    pthread_mutex_unlock(&g_rnn_tanh_module_lock);
    return result == CUDA_SUCCESS ? CUDNN_STATUS_NOT_SUPPORTED
                                  : rnn_map_driver_error(result);
  }
  entry->context = context;
  entry->context_id = context_id;
  entry->max_grid_x = (uint32_t)max_grid_x;
  entry->max_threads_per_block = (uint32_t)max_threads_per_block;
  entry->next = g_rnn_tanh_modules;
  g_rnn_tanh_modules = entry;
  *cache_out = entry;
  pthread_mutex_unlock(&g_rnn_tanh_module_lock);
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t rnn_tanh_ensure_training_kernels(
    struct rnn_tanh_module_cache *cache) {
  if (!cache)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  pthread_mutex_lock(&g_rnn_tanh_module_lock);
  if (cache->training_kernels_loaded) {
    pthread_mutex_unlock(&g_rnn_tanh_module_lock);
    return CUDNN_STATUS_SUCCESS;
  }
  struct kernel_spec {
    const char *name;
    CUfunction *function;
    size_t parameter_size;
  } specs[] = {
      {NVK_CUDNN_RNN_TANH_TRAINING_KERNEL_INIT, &cache->training_init,
       sizeof(nvk_cudnn_rnn_tanh_training_init_f32_params)},
      {NVK_CUDNN_RNN_TANH_TRAINING_KERNEL_LENGTHS, &cache->training_lengths,
       sizeof(nvk_cudnn_rnn_tanh_training_lengths_f32_params)},
      {NVK_CUDNN_RNN_TANH_TRAINING_KERNEL_LENGTHS_FULL,
       &cache->training_lengths_full,
       sizeof(nvk_cudnn_rnn_tanh_training_lengths_f32_params)},
      {NVK_CUDNN_RNN_TANH_TRAINING_KERNEL_STEP, &cache->training_step,
       sizeof(nvk_cudnn_rnn_tanh_training_step_f32_params)},
      {NVK_CUDNN_RNN_TANH_BACKWARD_KERNEL_DELTA, &cache->backward_delta,
       sizeof(nvk_cudnn_rnn_tanh_backward_delta_f32_params)},
      {NVK_CUDNN_RNN_TANH_BACKWARD_KERNEL_DX, &cache->backward_dx,
       sizeof(nvk_cudnn_rnn_tanh_backward_dx_f32_params)},
      {NVK_CUDNN_RNN_TANH_BACKWARD_KERNEL_DHX, &cache->backward_dhx,
       sizeof(nvk_cudnn_rnn_tanh_backward_dhx_f32_params)},
      {NVK_CUDNN_RNN_TANH_BACKWARD_KERNEL_DWEIGHTS, &cache->backward_weights,
       sizeof(nvk_cudnn_rnn_tanh_backward_weights_f32_params)},
  };
  cudnnStatus_t status = CUDNN_STATUS_SUCCESS;
  for (size_t index = 0; index < sizeof(specs) / sizeof(specs[0]); ++index) {
    CUresult result = cuModuleGetFunction(specs[index].function, cache->module,
                                          specs[index].name);
    if (result != CUDA_SUCCESS) {
      status = rnn_map_driver_error(result);
      break;
    }
    status = rnn_validate_kernel_abi(*specs[index].function,
                                     specs[index].parameter_size);
    if (status != CUDNN_STATUS_SUCCESS)
      break;
  }
  if (status == CUDNN_STATUS_SUCCESS)
    cache->training_kernels_loaded = true;
  pthread_mutex_unlock(&g_rnn_tanh_module_lock);
  return status;
}

static cudnnStatus_t rnn_tanh_launch(
    struct rnn_tanh_module_cache *cache, CUfunction function,
    const void *parameters, uint64_t work_items, CUstream stream) {
  if (!cache || !function || !parameters || work_items == 0)
    return CUDNN_STATUS_BAD_PARAM;
  const uint64_t blocks =
      (work_items + NVK_CUDNN_RNN_TANH_F32_BLOCK_SIZE - 1u) /
      NVK_CUDNN_RNN_TANH_F32_BLOCK_SIZE;
  if (blocks == 0 || blocks > cache->max_grid_x)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  void *arguments[] = {(void *)parameters};
  return rnn_map_driver_error(cuLaunchKernel(
      function, (unsigned int)blocks, 1, 1,
      NVK_CUDNN_RNN_TANH_F32_BLOCK_SIZE, 1, 1, 0, stream, arguments, NULL));
}

static cudnnStatus_t rnn_ensure_kernels(struct rnn_module_cache **cache_out) {
  if (!cache_out)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  *cache_out = NULL;

  CUcontext context = NULL;
  CUresult result = cuCtxGetCurrent(&context);
  if (result != CUDA_SUCCESS)
    return rnn_map_driver_error(result);
  if (!context)
    return CUDNN_STATUS_NOT_INITIALIZED;
  unsigned long long context_id = 0;
  result = cuCtxGetId(context, &context_id);
  if (result != CUDA_SUCCESS)
    return rnn_map_driver_error(result);

  pthread_mutex_lock(&g_rnn_module_lock);
  rnn_discard_destroyed_contexts();
  for (struct rnn_module_cache *entry = g_rnn_modules; entry;
       entry = entry->next) {
    if (entry->context == context && entry->context_id == context_id) {
      *cache_out = entry;
      pthread_mutex_unlock(&g_rnn_module_lock);
      return CUDNN_STATUS_SUCCESS;
    }
  }

  char path[PATH_MAX];
  if (!rnn_find_kernel_path(path, sizeof(path))) {
    pthread_mutex_unlock(&g_rnn_module_lock);
    return CUDNN_STATUS_NOT_SUPPORTED_RUNTIME_PREREQUISITE_MISSING;
  }
  struct rnn_module_cache *entry = calloc(1, sizeof(*entry));
  if (!entry) {
    pthread_mutex_unlock(&g_rnn_module_lock);
    return CUDNN_STATUS_ALLOC_FAILED;
  }
  result = cuModuleLoad(&entry->module, path);
  if (result == CUDA_SUCCESS)
    result = cuModuleGetFunction(&entry->init, entry->module,
                                 NVK_CUDNN_RNN_LSTM_F32_KERNEL_INIT);
  if (result == CUDA_SUCCESS)
    result = cuModuleGetFunction(&entry->step, entry->module,
                                 NVK_CUDNN_RNN_LSTM_F32_KERNEL_STEP);
  if (result == CUDA_SUCCESS)
    result = cuModuleGetFunction(&entry->init_reserve, entry->module,
                                 NVK_CUDNN_RNN_LSTM_F32_KERNEL_RESERVE);
  if (result != CUDA_SUCCESS) {
    if (entry->module)
      (void)cuModuleUnload(entry->module);
    free(entry);
    pthread_mutex_unlock(&g_rnn_module_lock);
    return rnn_map_driver_error(result);
  }
  cudnnStatus_t status = rnn_validate_kernel_abi(
      entry->init, sizeof(nvk_cudnn_rnn_lstm_init_f32_params));
  if (status == CUDNN_STATUS_SUCCESS)
    status = rnn_validate_kernel_abi(
        entry->step, sizeof(nvk_cudnn_rnn_lstm_step_f32_params));
  if (status == CUDNN_STATUS_SUCCESS)
    status = rnn_validate_kernel_abi(
        entry->init_reserve, sizeof(nvk_cudnn_rnn_lstm_init_reserve_f32_params));
  if (status != CUDNN_STATUS_SUCCESS) {
    (void)cuModuleUnload(entry->module);
    free(entry);
    pthread_mutex_unlock(&g_rnn_module_lock);
    return status;
  }

  CUdevice device = 0;
  int max_grid_x = 0;
  int max_threads_per_block = 0;
  result = cuCtxGetDevice(&device);
  if (result == CUDA_SUCCESS)
    result = cuDeviceGetAttribute(&max_grid_x,
                                  CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, device);
  if (result == CUDA_SUCCESS)
    result = cuDeviceGetAttribute(&max_threads_per_block,
                                  CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                                  device);
  if (result != CUDA_SUCCESS || max_grid_x <= 0 ||
      max_threads_per_block <
          (int)NVK_CUDNN_RNN_LSTM_F32_BLOCK_SIZE) {
    if (entry->module)
      (void)cuModuleUnload(entry->module);
    free(entry);
    pthread_mutex_unlock(&g_rnn_module_lock);
    return result == CUDA_SUCCESS ? CUDNN_STATUS_NOT_SUPPORTED
                                  : rnn_map_driver_error(result);
  }
  entry->context = context;
  entry->context_id = context_id;
  entry->max_grid_x = (uint32_t)max_grid_x;
  entry->max_threads_per_block = (uint32_t)max_threads_per_block;
  entry->next = g_rnn_modules;
  g_rnn_modules = entry;
  *cache_out = entry;
  pthread_mutex_unlock(&g_rnn_module_lock);
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t rnn_validate_configuration(
    cudnnRNNDescriptor_t descriptor, struct rnn_descriptor_info *info) {
  if (!descriptor || !info)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  memset(info, 0, sizeof(*info));
  cudnnStatus_t status = cudnnGetRNNDescriptor_v8(
      descriptor, &info->algo, &info->cell_mode, &info->bias_mode,
      &info->direction_mode, &info->input_mode, &info->data_type,
      &info->math_precision, &info->math_type, &info->input_size,
      &info->hidden_size, &info->projection_size, &info->num_layers,
      &info->dropout_desc, &info->aux_flags);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = cudnnRNNGetClip_v9(descriptor, &info->clip_mode,
                              &info->left_clip, &info->right_clip);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;

  if (info->algo != CUDNN_RNN_ALGO_STANDARD ||
      (info->cell_mode != CUDNN_LSTM &&
       info->cell_mode != CUDNN_RNN_TANH) ||
      info->bias_mode != CUDNN_RNN_DOUBLE_BIAS ||
      info->direction_mode != CUDNN_UNIDIRECTIONAL ||
      info->input_mode != CUDNN_LINEAR_INPUT ||
      info->data_type != CUDNN_DATA_FLOAT ||
      info->math_precision != CUDNN_DATA_FLOAT ||
      (info->math_type != CUDNN_DEFAULT_MATH &&
       info->math_type != CUDNN_FMA_MATH) ||
      info->input_size <= 0 || info->hidden_size <= 0 ||
      (info->projection_size != 0 &&
       info->projection_size != info->hidden_size) ||
      info->num_layers != 1 || info->dropout_desc == NULL ||
      info->aux_flags != CUDNN_RNN_PADDED_IO_ENABLED ||
      info->clip_mode != CUDNN_RNN_CLIP_NONE)
    return CUDNN_STATUS_NOT_SUPPORTED;
  return CUDNN_STATUS_SUCCESS;
}

static bool rnn_checked_mul_u64(uint64_t left, uint64_t right,
                                uint64_t *result) {
  if (!result || (right != 0 && left > UINT64_MAX / right))
    return false;
  *result = left * right;
  return true;
}

static cudnnStatus_t rnn_data_descriptor_info(
    cudnnRNNDataDescriptor_t descriptor, bool copy_lengths,
    struct rnn_data_info *info) {
  if (!descriptor || !info)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  memset(info, 0, sizeof(*info));
  cudnnStatus_t status = cudnnGetRNNDataDescriptor(
      descriptor, &info->data_type, &info->layout,
      &info->max_sequence_length, &info->batch_size, &info->vector_size,
      0, NULL, &info->padding_fill);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (copy_lengths) {
    info->sequence_lengths =
        (int *)calloc((size_t)info->batch_size, sizeof(*info->sequence_lengths));
    if (!info->sequence_lengths)
      return CUDNN_STATUS_ALLOC_FAILED;
    status = cudnnGetRNNDataDescriptor(
        descriptor, &info->data_type, &info->layout,
        &info->max_sequence_length, &info->batch_size, &info->vector_size,
        info->batch_size, info->sequence_lengths, &info->padding_fill);
    if (status != CUDNN_STATUS_SUCCESS) {
      free(info->sequence_lengths);
      info->sequence_lengths = NULL;
    }
  }
  return status;
}

static void rnn_free_data_info(struct rnn_data_info *info) {
  if (!info)
    return;
  free(info->sequence_lengths);
  info->sequence_lengths = NULL;
}

static cudnnStatus_t rnn_weight_space_size(
    const struct rnn_descriptor_info *info, size_t *size_out) {
  if (!info || !size_out)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  uint64_t ih = 0;
  uint64_t hh = 0;
  const uint64_t gates = info->cell_mode == CUDNN_LSTM ? 4u : 1u;
  uint64_t gate_ih = 0;
  uint64_t gate_hh = 0;
  uint64_t biases = 0;
  uint64_t total = 0;
  if (!rnn_checked_mul_u64((uint64_t)info->hidden_size,
                           (uint64_t)info->input_size, &ih) ||
      !rnn_checked_mul_u64((uint64_t)info->hidden_size,
                           (uint64_t)info->hidden_size, &hh) ||
      !rnn_checked_mul_u64(ih, gates, &gate_ih) ||
      !rnn_checked_mul_u64(hh, gates, &gate_hh) ||
      !rnn_checked_mul_u64((uint64_t)info->hidden_size, 2u * gates,
                           &biases) ||
      gate_ih > NVK_CUDNN_RNN_MAX_ELEMENTS ||
      gate_hh > NVK_CUDNN_RNN_MAX_ELEMENTS - gate_ih ||
      biases > NVK_CUDNN_RNN_MAX_ELEMENTS - gate_ih - gate_hh)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  total = gate_ih + gate_hh + biases;
  if (total > SIZE_MAX / sizeof(float))
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  *size_out = (size_t)total * sizeof(float);
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t rnn_workspace_size(
    const struct rnn_descriptor_info *rnn,
    const struct rnn_data_info *x, size_t *size_out) {
  if (!rnn || !x || !size_out)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  if (x->data_type != CUDNN_DATA_FLOAT ||
      x->layout != CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED ||
      x->vector_size != rnn->input_size || x->max_sequence_length <= 0 ||
      x->batch_size <= 0 || x->max_sequence_length > 65535)
    return CUDNN_STATUS_NOT_SUPPORTED;
  uint64_t sequence_elements = 0;
  uint64_t state_elements = 0;
  if (!rnn_checked_mul_u64((uint64_t)x->max_sequence_length,
                           (uint64_t)x->batch_size, &sequence_elements) ||
      !rnn_checked_mul_u64(sequence_elements,
                           (uint64_t)rnn->input_size, &sequence_elements) ||
      sequence_elements > NVK_CUDNN_RNN_MAX_ELEMENTS ||
      !rnn_checked_mul_u64((uint64_t)x->batch_size,
                           (uint64_t)rnn->hidden_size, &state_elements) ||
      state_elements > NVK_CUDNN_RNN_MAX_ELEMENTS ||
      state_elements > SIZE_MAX / sizeof(float))
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  *size_out = (size_t)state_elements * sizeof(float);
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t rnn_forward_storage(
    const struct rnn_descriptor_info *rnn, const struct rnn_data_info *x,
    cudnnForwardMode_t mode, size_t *workspace,
    nvk_cudnn_rnn_lstm_training_reserve_v1 *reserve) {
  cudnnStatus_t status = rnn_workspace_size(rnn, x, workspace);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  memset(reserve, 0, sizeof(*reserve));
  if (mode == CUDNN_FWD_MODE_INFERENCE)
    return CUDNN_STATUS_SUCCESS;
  if (mode != CUDNN_FWD_MODE_TRAINING)
    return CUDNN_STATUS_NOT_SUPPORTED;
  if (rnn->cell_mode == CUDNN_RNN_TANH) {
    nvk_cudnn_rnn_tanh_training_reserve_v1 tanh_reserve;
    if (nvk_cudnn_rnn_tanh_training_reserve_layout(
            (uint32_t)x->max_sequence_length, (uint32_t)x->batch_size,
            (uint32_t)rnn->input_size, (uint32_t)rnn->hidden_size,
            &tanh_reserve) != 0)
      return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    reserve->total_bytes = tanh_reserve.total_bytes;
    return CUDNN_STATUS_SUCCESS;
  }
  if (rnn->cell_mode != CUDNN_LSTM)
    return CUDNN_STATUS_NOT_SUPPORTED;
  if (nvk_cudnn_rnn_lstm_training_workspace_size(
          (uint32_t)x->batch_size, (uint32_t)rnn->hidden_size, workspace) != 0 ||
      nvk_cudnn_rnn_lstm_training_reserve_layout(
          (uint32_t)x->max_sequence_length, (uint32_t)x->batch_size,
          (uint32_t)rnn->input_size, (uint32_t)rnn->hidden_size, reserve) != 0)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t rnn_get_stream(cudnnHandle_t handle,
                                    cudaStream_t *stream) {
  if (!stream)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  cudnnStatus_t status = cudnnGetStream(handle, stream);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t rnn_tensor_state_info(
    cudnnTensorDescriptor_t descriptor, int batch_size, int hidden_size,
    struct rnn_state_info *info) {
  if (!descriptor || !info)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  cudnnDataType_t data_type = (cudnnDataType_t)-1;
  int rank = 0;
  int dimensions[5] = {0};
  int strides[5] = {0};
  cudnnStatus_t status = cudnnGetTensorNdDescriptor(
      descriptor, 5, &data_type, &rank, dimensions, strides);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (data_type != CUDNN_DATA_FLOAT)
    return CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
  if (rank != 3 || dimensions[0] != 1 || dimensions[1] != batch_size ||
      dimensions[2] != hidden_size)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  if (strides[1] <= 0 || strides[2] <= 0 ||
      (uint64_t)(uint32_t)strides[1] <
          (uint64_t)(uint32_t)(hidden_size - 1) * (uint32_t)strides[2] + 1u)
    return CUDNN_STATUS_NOT_SUPPORTED_LAYOUT;
  uint64_t span_elements =
      (uint64_t)(uint32_t)(batch_size - 1) * (uint32_t)strides[1] +
      (uint64_t)(uint32_t)(hidden_size - 1) * (uint32_t)strides[2] + 1u;
  if (span_elements > NVK_CUDNN_RNN_MAX_ELEMENTS ||
      span_elements > SIZE_MAX / sizeof(float) ||
      (uint64_t)(uint32_t)strides[1] > UINT32_MAX ||
      (uint64_t)(uint32_t)strides[2] > UINT32_MAX)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  info->batch_stride = (uint32_t)strides[1];
  info->hidden_stride = (uint32_t)strides[2];
  info->span_bytes = (size_t)span_elements * sizeof(float);
  return CUDNN_STATUS_SUCCESS;
}

static cudnnStatus_t rnn_validate_device_pointer(const void *pointer,
                                                  size_t bytes) {
  if (!pointer)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  if (((uintptr_t)pointer & (sizeof(float) - 1u)) != 0)
    return CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER;
  return nvk_cudnn_pooling_internal_validate_device_span(pointer, bytes);
}

static bool rnn_ranges_overlap(const void *left, size_t left_size,
                               const void *right, size_t right_size) {
  return left && right && left_size && right_size &&
         nvk_cudnn_pooling_internal_ranges_overlap(left, left_size, right,
                                                   right_size);
}

static cudnnStatus_t rnn_launch(struct rnn_module_cache *cache,
                                CUfunction function, const void *parameters,
                                uint64_t work_items, CUstream stream) {
  if (!cache || !function || !parameters || work_items == 0)
    return CUDNN_STATUS_BAD_PARAM;
  const uint64_t blocks =
      (work_items + NVK_CUDNN_RNN_LSTM_F32_BLOCK_SIZE - 1u) /
      NVK_CUDNN_RNN_LSTM_F32_BLOCK_SIZE;
  if (blocks == 0 || blocks > cache->max_grid_x)
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  void *arguments[] = {(void *)parameters};
  return rnn_map_driver_error(cuLaunchKernel(
      function, (unsigned int)blocks, 1, 1,
      NVK_CUDNN_RNN_LSTM_F32_BLOCK_SIZE, 1, 1, 0, stream, arguments, NULL));
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetRNNWeightSpaceSize(cudnnHandle_t handle,
                           cudnnRNNDescriptor_t rnn_desc,
                           size_t *weight_space_size) {
  cudnnStatus_t status = CUDNN_STATUS_BAD_PARAM;
  struct rnn_descriptor_info rnn;
  size_t size = 0;
  cudaStream_t stream = NULL;
  if (!weight_space_size) {
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    goto done;
  }
  status = rnn_get_stream(handle, &stream);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_validate_configuration(rnn_desc, &rnn);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_weight_space_size(&rnn, &size);
  if (status == CUDNN_STATUS_SUCCESS)
    *weight_space_size = size;
done:
  return rnn_record(status, "cudnnGetRNNWeightSpaceSize");
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetRNNWeightParams(cudnnHandle_t handle,
                        cudnnRNNDescriptor_t rnn_desc,
                        int32_t pseudo_layer, size_t weight_space_size,
                        const void *weight_space, int32_t linear_layer_id,
                        cudnnTensorDescriptor_t matrix_desc, void **matrix,
                        cudnnTensorDescriptor_t bias_desc, void **bias) {
  cudnnStatus_t status = CUDNN_STATUS_BAD_PARAM;
  struct rnn_descriptor_info rnn;
  size_t required_size = 0;
  cudaStream_t stream = NULL;
  if (matrix)
    *matrix = NULL;
  if (bias)
    *bias = NULL;
  status = rnn_get_stream(handle, &stream);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_validate_configuration(rnn_desc, &rnn);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  const bool vanilla_tanh = rnn.cell_mode == CUDNN_RNN_TANH;
  const int32_t linear_count = vanilla_tanh ? 2 : 8;
  const int32_t input_linear_count = vanilla_tanh ? 1 : 4;
  const uint64_t gate_count = vanilla_tanh ? 1u : 4u;
  if (pseudo_layer != 0 || linear_layer_id < 0 ||
      linear_layer_id >= linear_count) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  if (!matrix_desc && !matrix && !bias_desc && !bias) {
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    goto done;
  }
  status = rnn_weight_space_size(&rnn, &required_size);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (weight_space_size < required_size) {
    status = CUDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT;
    goto done;
  }
  if ((matrix || bias) && !weight_space) {
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    goto done;
  }

  const uint64_t hidden = (uint32_t)rnn.hidden_size;
  const uint64_t input = (uint32_t)rnn.input_size;
  const uint64_t ih_elements = gate_count * hidden * input;
  const uint64_t hh_elements = gate_count * hidden * hidden;
  const uint64_t bias_offset = ih_elements + hh_elements;
  const uint64_t gate = vanilla_tanh ? 0u : (uint32_t)linear_layer_id % 4u;
  const bool input_linear = linear_layer_id < input_linear_count;
  if (matrix_desc) {
    const int dimensions[3] = {
        1, rnn.hidden_size, input_linear ? rnn.input_size : rnn.hidden_size};
    const int strides[3] = {
        rnn.hidden_size * dimensions[2], dimensions[2], 1};
    status = cudnnSetTensorNdDescriptor(matrix_desc, CUDNN_DATA_FLOAT, 3,
                                        dimensions, strides);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  if (bias_desc) {
    const int dimensions[3] = {1, 1, rnn.hidden_size};
    const int strides[3] = {rnn.hidden_size, rnn.hidden_size, 1};
    status = cudnnSetTensorNdDescriptor(bias_desc, CUDNN_DATA_FLOAT, 3,
                                        dimensions, strides);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  if (matrix) {
    const uint64_t matrix_element_offset =
        input_linear
            ? (uint64_t)linear_layer_id * hidden * input
            : ih_elements + gate * hidden * hidden;
    *matrix = (void *)((uintptr_t)weight_space +
                       (uintptr_t)(matrix_element_offset * sizeof(float)));
  }
  if (bias) {
    const uint64_t bias_element_offset =
        bias_offset + (uint64_t)linear_layer_id * hidden;
    *bias = (void *)((uintptr_t)weight_space +
                     (uintptr_t)(bias_element_offset * sizeof(float)));
  }
  status = CUDNN_STATUS_SUCCESS;
done:
  return rnn_record(status, "cudnnGetRNNWeightParams");
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnGetRNNTempSpaceSizes(cudnnHandle_t handle,
                          cudnnRNNDescriptor_t rnn_desc,
                          cudnnForwardMode_t forward_mode,
                          cudnnRNNDataDescriptor_t x_desc,
                          size_t *work_space_size,
                          size_t *reserve_space_size) {
  cudnnStatus_t status = CUDNN_STATUS_BAD_PARAM;
  struct rnn_descriptor_info rnn;
  struct rnn_data_info x;
  size_t workspace = 0;
  nvk_cudnn_rnn_lstm_training_reserve_v1 reserve;
  cudaStream_t stream = NULL;
  if (!work_space_size ||
      (forward_mode == CUDNN_FWD_MODE_TRAINING && !reserve_space_size)) {
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    goto done;
  }
  status = rnn_get_stream(handle, &stream);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_validate_configuration(rnn_desc, &rnn);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_data_descriptor_info(x_desc, false, &x);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_forward_storage(&rnn, &x, forward_mode, &workspace, &reserve);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  *work_space_size = workspace;
  if (reserve_space_size)
    *reserve_space_size = (size_t)reserve.total_bytes;
done:
  return rnn_record(status, "cudnnGetRNNTempSpaceSizes");
}

static cudnnStatus_t rnn_forward_tanh(
    cudnnHandle_t handle, const struct rnn_descriptor_info *rnn,
    cudnnForwardMode_t forward_mode,
    const int32_t device_sequence_lengths[],
    const struct rnn_data_info *x_info, const void *x_pointer,
    const struct rnn_data_info *y_info, void *y_pointer,
    cudnnTensorDescriptor_t h_desc, const void *hx_pointer,
    void *hy_pointer, cudnnTensorDescriptor_t c_desc,
    const void *cx_pointer, void *cy_pointer,
    size_t weight_space_size, const void *weight_space,
    size_t work_space_size, void *work_space,
    size_t reserve_space_size, void *reserve_space) {
  cudnnStatus_t status = CUDNN_STATUS_BAD_PARAM;
  struct rnn_state_info h_state;
  struct rnn_tanh_module_cache *cache = NULL;
  size_t required_weight_size = 0;
  size_t required_workspace_size = 0;
  uint64_t input_elements = 0;
  uint64_t output_elements = 0;
  uint64_t state_elements = 0;
  size_t input_bytes = 0;
  size_t output_bytes = 0;
  size_t required_reserve_size = 0;
  cudaStream_t stream = NULL;

  if (forward_mode != CUDNN_FWD_MODE_INFERENCE &&
      forward_mode != CUDNN_FWD_MODE_TRAINING)
    return CUDNN_STATUS_NOT_SUPPORTED;
  if (c_desc || cx_pointer || cy_pointer)
    return CUDNN_STATUS_NOT_SUPPORTED;
  status = rnn_get_stream(handle, &stream);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (!x_info || !y_info ||
      x_info->data_type != CUDNN_DATA_FLOAT ||
      y_info->data_type != CUDNN_DATA_FLOAT ||
      x_info->layout != CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED ||
      y_info->layout != x_info->layout ||
      x_info->max_sequence_length <= 0 ||
      x_info->max_sequence_length != y_info->max_sequence_length ||
      x_info->batch_size <= 0 || x_info->batch_size != y_info->batch_size ||
      x_info->vector_size != rnn->input_size ||
      y_info->vector_size != rnn->hidden_size)
    return CUDNN_STATUS_NOT_SUPPORTED;
  for (int batch = 0; batch < x_info->batch_size; ++batch) {
    if (x_info->sequence_lengths[batch] != y_info->sequence_lengths[batch])
      return CUDNN_STATUS_BAD_PARAM;
    if (forward_mode == CUDNN_FWD_MODE_INFERENCE &&
        !device_sequence_lengths &&
        x_info->sequence_lengths[batch] != x_info->max_sequence_length)
      return CUDNN_STATUS_BAD_PARAM;
  }
  status = rnn_tensor_state_info(h_desc, x_info->batch_size,
                                 rnn->hidden_size, &h_state);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = rnn_weight_space_size(rnn, &required_weight_size);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  nvk_cudnn_rnn_lstm_training_reserve_v1 empty_reserve;
  status = rnn_forward_storage(rnn, x_info, forward_mode,
                               &required_workspace_size, &empty_reserve);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  required_reserve_size = (size_t)empty_reserve.total_bytes;
  if (weight_space_size < required_weight_size ||
      work_space_size < required_workspace_size)
    return CUDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT;
  if (reserve_space_size < required_reserve_size)
    return CUDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT;
  if (required_reserve_size == 0 && reserve_space_size != 0)
    return CUDNN_STATUS_NOT_SUPPORTED;
  if (required_reserve_size && !reserve_space)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  if (!x_pointer || !y_pointer || !weight_space || !work_space)
    return CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
  if (!rnn_checked_mul_u64((uint64_t)x_info->max_sequence_length,
                           (uint64_t)x_info->batch_size, &input_elements) ||
      !rnn_checked_mul_u64(input_elements, (uint64_t)rnn->input_size,
                           &input_elements) ||
      !rnn_checked_mul_u64((uint64_t)y_info->max_sequence_length,
                           (uint64_t)y_info->batch_size, &output_elements) ||
      !rnn_checked_mul_u64(output_elements, (uint64_t)rnn->hidden_size,
                           &output_elements) ||
      !rnn_checked_mul_u64((uint64_t)x_info->batch_size,
                           (uint64_t)rnn->hidden_size, &state_elements) ||
      input_elements > NVK_CUDNN_RNN_MAX_ELEMENTS ||
      output_elements > NVK_CUDNN_RNN_MAX_ELEMENTS ||
      state_elements > NVK_CUDNN_RNN_MAX_ELEMENTS ||
      input_elements > SIZE_MAX / sizeof(float) ||
      output_elements > SIZE_MAX / sizeof(float) ||
      state_elements > SIZE_MAX / sizeof(float))
    return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
  input_bytes = (size_t)input_elements * sizeof(float);
  output_bytes = (size_t)output_elements * sizeof(float);
  status = rnn_validate_device_pointer(x_pointer, input_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = rnn_validate_device_pointer(y_pointer, output_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = rnn_validate_device_pointer(weight_space, required_weight_size);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  status = rnn_validate_device_pointer(work_space, required_workspace_size);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (hx_pointer) {
    status = rnn_validate_device_pointer(hx_pointer, h_state.span_bytes);
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
  }
  if (hy_pointer) {
    status = rnn_validate_device_pointer(hy_pointer, h_state.span_bytes);
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
  }
  const size_t lengths_bytes = (size_t)x_info->batch_size * sizeof(int32_t);
  if (device_sequence_lengths) {
    if (((uintptr_t)device_sequence_lengths & (sizeof(int32_t) - 1u)) != 0)
      return CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER;
    status = nvk_cudnn_pooling_internal_validate_device_span(
        device_sequence_lengths, lengths_bytes);
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
  }
  if (required_reserve_size) {
    if (((uintptr_t)reserve_space &
         (_Alignof(nvk_cudnn_rnn_tanh_training_reserve_v1) - 1u)) != 0)
      return CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER;
    status = rnn_validate_device_pointer(reserve_space,
                                         required_reserve_size);
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
  }

  if (rnn_ranges_overlap(x_pointer, input_bytes, y_pointer, output_bytes) ||
      rnn_ranges_overlap(y_pointer, output_bytes, weight_space,
                         required_weight_size) ||
      rnn_ranges_overlap(y_pointer, output_bytes, work_space,
                         required_workspace_size) ||
      rnn_ranges_overlap(x_pointer, input_bytes, work_space,
                         required_workspace_size) ||
      rnn_ranges_overlap(weight_space, required_weight_size, work_space,
                         required_workspace_size) ||
      rnn_ranges_overlap(hx_pointer, h_state.span_bytes, y_pointer,
                         output_bytes) ||
      rnn_ranges_overlap(hx_pointer, h_state.span_bytes, work_space,
                         required_workspace_size) ||
      rnn_ranges_overlap(hy_pointer, h_state.span_bytes, x_pointer,
                         input_bytes) ||
      rnn_ranges_overlap(hy_pointer, h_state.span_bytes, y_pointer,
                         output_bytes) ||
      rnn_ranges_overlap(hy_pointer, h_state.span_bytes, work_space,
                         required_workspace_size) ||
      rnn_ranges_overlap(hy_pointer, h_state.span_bytes, weight_space,
                         required_weight_size) ||
      rnn_ranges_overlap(hx_pointer, h_state.span_bytes, weight_space,
                         required_weight_size) ||
      rnn_ranges_overlap(hy_pointer, h_state.span_bytes, hx_pointer,
                         h_state.span_bytes) ||
      rnn_ranges_overlap(reserve_space, required_reserve_size, x_pointer,
                         input_bytes) ||
      rnn_ranges_overlap(reserve_space, required_reserve_size, y_pointer,
                         output_bytes) ||
      rnn_ranges_overlap(reserve_space, required_reserve_size, weight_space,
                         required_weight_size) ||
      rnn_ranges_overlap(reserve_space, required_reserve_size, work_space,
                         required_workspace_size) ||
      rnn_ranges_overlap(reserve_space, required_reserve_size, hx_pointer,
                         h_state.span_bytes) ||
      rnn_ranges_overlap(reserve_space, required_reserve_size, hy_pointer,
                         h_state.span_bytes))
    return CUDNN_STATUS_BAD_PARAM;
  if (device_sequence_lengths &&
      (rnn_ranges_overlap(device_sequence_lengths, lengths_bytes,
                          y_pointer, output_bytes) ||
       rnn_ranges_overlap(device_sequence_lengths, lengths_bytes,
                          work_space, required_workspace_size) ||
       rnn_ranges_overlap(device_sequence_lengths, lengths_bytes,
                          hx_pointer, h_state.span_bytes) ||
       rnn_ranges_overlap(device_sequence_lengths, lengths_bytes,
                          hy_pointer, h_state.span_bytes) ||
       rnn_ranges_overlap(device_sequence_lengths, lengths_bytes,
                          weight_space, required_weight_size) ||
       rnn_ranges_overlap(device_sequence_lengths, lengths_bytes,
                          reserve_space, required_reserve_size)))
    return CUDNN_STATUS_BAD_PARAM;

  status = rnn_tanh_ensure_kernels(&cache);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;
  if (required_reserve_size) {
    status = rnn_tanh_ensure_training_kernels(cache);
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
  }
  const nvk_cudnn_rnn_tanh_init_f32_params init = {
      .hx = (uint64_t)(uintptr_t)hx_pointer,
      .hy = (uint64_t)(uintptr_t)hy_pointer,
      .initial_hidden = (uint64_t)(uintptr_t)work_space,
      .batch_size = (uint32_t)x_info->batch_size,
      .hidden_size = (uint32_t)rnn->hidden_size,
      .hx_batch_stride = h_state.batch_stride,
      .hx_hidden_stride = h_state.hidden_stride,
      .hy_batch_stride = h_state.batch_stride,
      .hy_hidden_stride = h_state.hidden_stride};
  status = rnn_tanh_launch(cache, cache->init, &init, state_elements,
                           (CUstream)stream);
  if (status != CUDNN_STATUS_SUCCESS)
    return status;

  nvk_cudnn_rnn_tanh_training_reserve_v1 training_layout;
  if (required_reserve_size) {
    if (nvk_cudnn_rnn_tanh_training_reserve_layout(
            (uint32_t)x_info->max_sequence_length,
            (uint32_t)x_info->batch_size, (uint32_t)rnn->input_size,
            (uint32_t)rnn->hidden_size, &training_layout) != 0)
      return CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    const nvk_cudnn_rnn_tanh_training_init_f32_params reserve_init = {
        .reserve_space = (uint64_t)(uintptr_t)reserve_space,
        .max_sequence_length = (uint32_t)x_info->max_sequence_length,
        .batch_size = (uint32_t)x_info->batch_size,
        .input_size = (uint32_t)rnn->input_size,
        .hidden_size = (uint32_t)rnn->hidden_size,
        .sequence_lengths_offset = training_layout.sequence_lengths_offset,
        .hidden_values_offset = training_layout.hidden_values_offset,
        .hidden_deltas_offset = training_layout.hidden_deltas_offset,
        .total_bytes = training_layout.total_bytes};
    status = rnn_tanh_launch(cache, cache->training_init, &reserve_init, 1,
                             (CUstream)stream);
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
    const nvk_cudnn_rnn_tanh_training_lengths_f32_params sequence_init = {
        .reserve_space = (uint64_t)(uintptr_t)reserve_space,
        .device_sequence_lengths =
            (uint64_t)(uintptr_t)device_sequence_lengths,
        .max_sequence_length = (uint32_t)x_info->max_sequence_length,
        .batch_size = (uint32_t)x_info->batch_size,
        .sequence_lengths_offset = training_layout.sequence_lengths_offset};
    if (device_sequence_lengths) {
      status = rnn_tanh_launch(cache, cache->training_lengths, &sequence_init,
                               (uint64_t)x_info->batch_size,
                               (CUstream)stream);
      if (status != CUDNN_STATUS_SUCCESS)
        return status;
    } else {
      const CUdeviceptr lengths_destination =
          (CUdeviceptr)(uintptr_t)reserve_space +
          (CUdeviceptr)training_layout.sequence_lengths_offset;
      status = rnn_map_driver_error(cuMemcpyHtoD_v2(
          lengths_destination, x_info->sequence_lengths,
          (size_t)x_info->batch_size * sizeof(int32_t)));
      if (status != CUDNN_STATUS_SUCCESS)
        return status;
    }
  }

  for (uint32_t time = 0;
       time < (uint32_t)x_info->max_sequence_length; ++time) {
    if (required_reserve_size) {
      const nvk_cudnn_rnn_tanh_training_step_f32_params step = {
          .x = (uint64_t)(uintptr_t)x_pointer,
          .y = (uint64_t)(uintptr_t)y_pointer,
          .weight_space = (uint64_t)(uintptr_t)weight_space,
          .device_sequence_lengths =
              (uint64_t)(uintptr_t)device_sequence_lengths,
          .initial_hidden = (uint64_t)(uintptr_t)work_space,
          .hy = (uint64_t)(uintptr_t)hy_pointer,
          .reserve_space = (uint64_t)(uintptr_t)reserve_space,
          .time = time,
          .max_sequence_length = (uint32_t)x_info->max_sequence_length,
          .batch_size = (uint32_t)x_info->batch_size,
          .input_size = (uint32_t)rnn->input_size,
          .hidden_size = (uint32_t)rnn->hidden_size,
          .hy_batch_stride = h_state.batch_stride,
          .hy_hidden_stride = h_state.hidden_stride,
          .padding_fill = y_info->padding_fill};
      status = rnn_tanh_launch(cache, cache->training_step, &step,
                               state_elements, (CUstream)stream);
      if (status != CUDNN_STATUS_SUCCESS)
        return status;
      continue;
    }
    const nvk_cudnn_rnn_tanh_step_f32_params step = {
        .x = (uint64_t)(uintptr_t)x_pointer,
        .y = (uint64_t)(uintptr_t)y_pointer,
        .weight_space = (uint64_t)(uintptr_t)weight_space,
        .device_sequence_lengths =
            (uint64_t)(uintptr_t)device_sequence_lengths,
        .initial_hidden = (uint64_t)(uintptr_t)work_space,
        .hy = (uint64_t)(uintptr_t)hy_pointer,
        .time = time,
        .max_sequence_length = (uint32_t)x_info->max_sequence_length,
        .batch_size = (uint32_t)x_info->batch_size,
        .input_size = (uint32_t)rnn->input_size,
        .hidden_size = (uint32_t)rnn->hidden_size,
        .hy_batch_stride = h_state.batch_stride,
        .hy_hidden_stride = h_state.hidden_stride,
        .padding_fill = y_info->padding_fill};
    status = rnn_tanh_launch(cache, cache->step, &step, state_elements,
                             (CUstream)stream);
    if (status != CUDNN_STATUS_SUCCESS)
      return status;
  }
  return CUDNN_STATUS_SUCCESS;
}

CUDNNAPI cudnnStatus_t CUDNNWINAPI
cudnnRNNForward(cudnnHandle_t handle, cudnnRNNDescriptor_t rnn_desc,
                cudnnForwardMode_t forward_mode,
                const int32_t device_sequence_lengths[],
                cudnnRNNDataDescriptor_t x_desc, const void *x_pointer,
                cudnnRNNDataDescriptor_t y_desc, void *y_pointer,
                cudnnTensorDescriptor_t h_desc, const void *hx_pointer,
                void *hy_pointer, cudnnTensorDescriptor_t c_desc,
                const void *cx_pointer, void *cy_pointer,
                size_t weight_space_size, const void *weight_space,
                size_t work_space_size, void *work_space,
                size_t reserve_space_size, void *reserve_space) {
  cudnnStatus_t status = CUDNN_STATUS_BAD_PARAM;
  struct rnn_descriptor_info rnn;
  struct rnn_data_info x_info;
  struct rnn_data_info y_info;
  struct rnn_state_info h_state;
  struct rnn_state_info c_state;
  nvk_cudnn_rnn_lstm_training_reserve_v1 reserve_layout;
  struct rnn_module_cache *cache = NULL;
  size_t required_weight_size = 0;
  size_t required_workspace_size = 0;
  uint64_t input_elements = 0;
  uint64_t output_elements = 0;
  uint64_t state_elements = 0;
  size_t input_bytes = 0;
  size_t output_bytes = 0;
  cudaStream_t stream = NULL;
  bool x_info_ready = false;
  bool y_info_ready = false;
  memset(&x_info, 0, sizeof(x_info));
  memset(&y_info, 0, sizeof(y_info));

  if (forward_mode != CUDNN_FWD_MODE_INFERENCE &&
      forward_mode != CUDNN_FWD_MODE_TRAINING) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }
  status = rnn_get_stream(handle, &stream);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_validate_configuration(rnn_desc, &rnn);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_data_descriptor_info(x_desc, true, &x_info);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  x_info_ready = true;
  status = rnn_data_descriptor_info(y_desc, true, &y_info);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  y_info_ready = true;
  if (rnn.cell_mode == CUDNN_RNN_TANH) {
    status = rnn_forward_tanh(
        handle, &rnn, forward_mode, device_sequence_lengths, &x_info,
        x_pointer, &y_info, y_pointer, h_desc, hx_pointer, hy_pointer,
        c_desc, cx_pointer, cy_pointer, weight_space_size, weight_space,
        work_space_size, work_space, reserve_space_size, reserve_space);
    goto done;
  }
  if (x_info.data_type != CUDNN_DATA_FLOAT ||
      y_info.data_type != CUDNN_DATA_FLOAT ||
      x_info.layout != y_info.layout ||
      x_info.max_sequence_length != y_info.max_sequence_length ||
      x_info.batch_size != y_info.batch_size ||
      x_info.vector_size != rnn.input_size ||
      y_info.vector_size != rnn.hidden_size ||
      x_info.layout != CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }
  for (int batch = 0; batch < x_info.batch_size; ++batch) {
    if (x_info.sequence_lengths[batch] != y_info.sequence_lengths[batch]) {
      status = CUDNN_STATUS_BAD_PARAM;
      goto done;
    }
  }
  status = rnn_tensor_state_info(h_desc, x_info.batch_size,
                                 rnn.hidden_size, &h_state);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_tensor_state_info(c_desc, x_info.batch_size,
                                 rnn.hidden_size, &c_state);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_weight_space_size(&rnn, &required_weight_size);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_forward_storage(&rnn, &x_info, forward_mode,
                               &required_workspace_size, &reserve_layout);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (weight_space_size < required_weight_size ||
      work_space_size < required_workspace_size) {
    status = CUDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT;
    goto done;
  }
  const size_t required_reserve_size = (size_t)reserve_layout.total_bytes;
  if (required_reserve_size > reserve_space_size) {
    status = CUDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT;
    goto done;
  }
  if (!required_reserve_size && reserve_space_size != 0) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }
  if (!x_pointer || !y_pointer || !weight_space || !work_space) {
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    goto done;
  }
  if (!rnn_checked_mul_u64((uint64_t)x_info.max_sequence_length,
                           (uint64_t)x_info.batch_size, &input_elements) ||
      !rnn_checked_mul_u64(input_elements, (uint64_t)rnn.input_size,
                           &input_elements) ||
      !rnn_checked_mul_u64((uint64_t)y_info.max_sequence_length,
                           (uint64_t)y_info.batch_size, &output_elements) ||
      !rnn_checked_mul_u64(output_elements, (uint64_t)rnn.hidden_size,
                           &output_elements) ||
      !rnn_checked_mul_u64((uint64_t)x_info.batch_size,
                           (uint64_t)rnn.hidden_size, &state_elements) ||
      input_elements > NVK_CUDNN_RNN_MAX_ELEMENTS ||
      output_elements > NVK_CUDNN_RNN_MAX_ELEMENTS ||
      state_elements > NVK_CUDNN_RNN_MAX_ELEMENTS ||
      input_elements > SIZE_MAX / sizeof(float) ||
      output_elements > SIZE_MAX / sizeof(float) ||
      state_elements > SIZE_MAX / sizeof(float)) {
    status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    goto done;
  }
  input_bytes = (size_t)input_elements * sizeof(float);
  output_bytes = (size_t)output_elements * sizeof(float);
  status = rnn_validate_device_pointer(x_pointer, input_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_validate_device_pointer(y_pointer, output_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_validate_device_pointer(weight_space, required_weight_size);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_validate_device_pointer(work_space, required_workspace_size);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (hx_pointer) {
    status = rnn_validate_device_pointer(hx_pointer, h_state.span_bytes);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  if (hy_pointer) {
    status = rnn_validate_device_pointer(hy_pointer, h_state.span_bytes);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  if (cx_pointer) {
    status = rnn_validate_device_pointer(cx_pointer, c_state.span_bytes);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  if (cy_pointer) {
    status = rnn_validate_device_pointer(cy_pointer, c_state.span_bytes);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  if (device_sequence_lengths) {
    const size_t lengths_bytes = (size_t)x_info.batch_size * sizeof(int32_t);
    if (((uintptr_t)device_sequence_lengths & (sizeof(int32_t) - 1u)) != 0) {
      status = CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER;
      goto done;
    }
    status = nvk_cudnn_pooling_internal_validate_device_span(
        device_sequence_lengths, lengths_bytes);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }

  if (rnn_ranges_overlap(x_pointer, input_bytes, y_pointer, output_bytes) ||
      rnn_ranges_overlap(y_pointer, output_bytes, weight_space,
                         required_weight_size) ||
      rnn_ranges_overlap(y_pointer, output_bytes, work_space,
                         required_workspace_size) ||
      rnn_ranges_overlap(x_pointer, input_bytes, work_space,
                         required_workspace_size) ||
      rnn_ranges_overlap(weight_space, required_weight_size, work_space,
                         required_workspace_size) ||
      rnn_ranges_overlap(hx_pointer, h_state.span_bytes, y_pointer,
                         output_bytes) ||
      rnn_ranges_overlap(cx_pointer, c_state.span_bytes, y_pointer,
                         output_bytes) ||
      rnn_ranges_overlap(hy_pointer, h_state.span_bytes, x_pointer,
                         input_bytes) ||
      rnn_ranges_overlap(cy_pointer, c_state.span_bytes, x_pointer,
                         input_bytes) ||
      rnn_ranges_overlap(hy_pointer, h_state.span_bytes, y_pointer,
                         output_bytes) ||
      rnn_ranges_overlap(cy_pointer, c_state.span_bytes, y_pointer,
                         output_bytes) ||
      rnn_ranges_overlap(hy_pointer, h_state.span_bytes, hx_pointer,
                         h_state.span_bytes) ||
      rnn_ranges_overlap(hy_pointer, h_state.span_bytes, cx_pointer,
                         c_state.span_bytes) ||
      rnn_ranges_overlap(cy_pointer, c_state.span_bytes, hx_pointer,
                         h_state.span_bytes) ||
      rnn_ranges_overlap(cy_pointer, c_state.span_bytes, cx_pointer,
                         c_state.span_bytes) ||
      rnn_ranges_overlap(hy_pointer, h_state.span_bytes, cy_pointer,
                         c_state.span_bytes) ||
      rnn_ranges_overlap(hx_pointer, h_state.span_bytes, work_space,
                         required_workspace_size) ||
      rnn_ranges_overlap(cx_pointer, c_state.span_bytes, work_space,
                         required_workspace_size) ||
      rnn_ranges_overlap(hy_pointer, h_state.span_bytes, work_space,
                         required_workspace_size) ||
      rnn_ranges_overlap(cy_pointer, c_state.span_bytes, work_space,
                         required_workspace_size) ||
      rnn_ranges_overlap(hx_pointer, h_state.span_bytes, weight_space,
                         required_weight_size) ||
      rnn_ranges_overlap(cx_pointer, c_state.span_bytes, weight_space,
                         required_weight_size) ||
      rnn_ranges_overlap(hy_pointer, h_state.span_bytes, weight_space,
                         required_weight_size) ||
      rnn_ranges_overlap(cy_pointer, c_state.span_bytes, weight_space,
                         required_weight_size) ||
      rnn_ranges_overlap(hy_pointer, h_state.span_bytes, x_pointer,
                         input_bytes) ||
      rnn_ranges_overlap(cy_pointer, c_state.span_bytes, x_pointer,
                         input_bytes)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  if (device_sequence_lengths &&
      (rnn_ranges_overlap(device_sequence_lengths,
                          (size_t)x_info.batch_size * sizeof(int32_t),
                          y_pointer, output_bytes) ||
       rnn_ranges_overlap(device_sequence_lengths,
                          (size_t)x_info.batch_size * sizeof(int32_t),
                          work_space, required_workspace_size) ||
       rnn_ranges_overlap(device_sequence_lengths,
                          (size_t)x_info.batch_size * sizeof(int32_t),
                          hy_pointer, h_state.span_bytes) ||
       rnn_ranges_overlap(device_sequence_lengths,
                          (size_t)x_info.batch_size * sizeof(int32_t),
                          cy_pointer, c_state.span_bytes))) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  if (required_reserve_size) {
    if ((uintptr_t)reserve_space % _Alignof(nvk_cudnn_rnn_lstm_training_reserve_v1)) {
      status = CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER;
      goto done;
    }
    status = rnn_validate_device_pointer(reserve_space, required_reserve_size);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
    const struct { const void *pointer; size_t bytes; } other_buffers[] = {
        {x_pointer, input_bytes}, {y_pointer, output_bytes},
        {hx_pointer, h_state.span_bytes}, {hy_pointer, h_state.span_bytes},
        {cx_pointer, c_state.span_bytes}, {cy_pointer, c_state.span_bytes},
        {weight_space, required_weight_size}, {work_space, required_workspace_size},
        {device_sequence_lengths, (size_t)x_info.batch_size * sizeof(int32_t)}};
    for (size_t index = 0; index < sizeof(other_buffers) / sizeof(other_buffers[0]);
         ++index) {
      if (rnn_ranges_overlap(reserve_space, required_reserve_size,
                             other_buffers[index].pointer,
                             other_buffers[index].bytes)) {
        status = CUDNN_STATUS_BAD_PARAM;
        goto done;
      }
    }
  }
  status = rnn_ensure_kernels(&cache);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  if (required_reserve_size) {
    const nvk_cudnn_rnn_lstm_init_reserve_f32_params init_reserve = {
        .reserve_space = (uint64_t)(uintptr_t)reserve_space,
        .layout = reserve_layout,
    };
    status = rnn_launch(cache, cache->init_reserve, &init_reserve, 1,
                        (CUstream)stream);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }

  nvk_cudnn_rnn_lstm_init_f32_params init = {0};
  init.hx = (uint64_t)(uintptr_t)hx_pointer;
  init.cx = (uint64_t)(uintptr_t)cx_pointer;
  init.hy = (uint64_t)(uintptr_t)hy_pointer;
  init.cy = (uint64_t)(uintptr_t)cy_pointer;
  init.cell_state = (uint64_t)(uintptr_t)work_space;
  init.batch_size = (uint32_t)x_info.batch_size;
  init.hidden_size = (uint32_t)rnn.hidden_size;
  init.hx_batch_stride = h_state.batch_stride;
  init.hx_hidden_stride = h_state.hidden_stride;
  init.cx_batch_stride = c_state.batch_stride;
  init.cx_hidden_stride = c_state.hidden_stride;
  init.hy_batch_stride = h_state.batch_stride;
  init.hy_hidden_stride = h_state.hidden_stride;
  init.cy_batch_stride = c_state.batch_stride;
  init.cy_hidden_stride = c_state.hidden_stride;
  status = rnn_launch(cache, cache->init, &init, state_elements,
                      (CUstream)stream);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  for (uint32_t time = 0;
       time < (uint32_t)x_info.max_sequence_length; ++time) {
    nvk_cudnn_rnn_lstm_step_f32_params step = {0};
    step.x = (uint64_t)(uintptr_t)x_pointer;
    step.y = (uint64_t)(uintptr_t)y_pointer;
    step.weight_space = (uint64_t)(uintptr_t)weight_space;
    step.device_sequence_lengths =
        (uint64_t)(uintptr_t)device_sequence_lengths;
    step.hx = (uint64_t)(uintptr_t)hx_pointer;
    step.cell_state = (uint64_t)(uintptr_t)work_space;
    step.hy = (uint64_t)(uintptr_t)hy_pointer;
    step.cy = (uint64_t)(uintptr_t)cy_pointer;
    step.time = time;
    step.max_sequence_length = (uint32_t)x_info.max_sequence_length;
    step.batch_size = (uint32_t)x_info.batch_size;
    step.input_size = (uint32_t)rnn.input_size;
    step.hidden_size = (uint32_t)rnn.hidden_size;
    step.layout = (uint32_t)x_info.layout;
    step.hx_batch_stride = h_state.batch_stride;
    step.hx_hidden_stride = h_state.hidden_stride;
    step.hy_batch_stride = h_state.batch_stride;
    step.hy_hidden_stride = h_state.hidden_stride;
    step.cy_batch_stride = c_state.batch_stride;
    step.cy_hidden_stride = c_state.hidden_stride;
    step.padding_fill = y_info.padding_fill;
    step.training_reserve =
        required_reserve_size ? (uint64_t)(uintptr_t)reserve_space : 0;
    status = rnn_launch(cache, cache->step, &step, state_elements,
                        (CUstream)stream);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  status = CUDNN_STATUS_SUCCESS;
done:
  if (x_info_ready)
    rnn_free_data_info(&x_info);
  if (y_info_ready)
    rnn_free_data_info(&y_info);
  return rnn_record(status, "cudnnRNNForward");
}

cudnnStatus_t nvk_cudnn_rnn_tanh_backward_data_v8(
    cudnnHandle_t handle, cudnnRNNDescriptor_t rnn_desc,
    const int32_t device_sequence_lengths[], cudnnRNNDataDescriptor_t y_desc,
    const void *y_pointer, const void *dy_pointer,
    cudnnRNNDataDescriptor_t x_desc, void *dx_pointer,
    cudnnTensorDescriptor_t h_desc, const void *hx_pointer,
    const void *dhy_pointer, void *dhx_pointer,
    cudnnTensorDescriptor_t c_desc, const void *cx_pointer,
    const void *dcy_pointer, void *dcx_pointer, size_t weight_space_size,
    const void *weight_space, size_t work_space_size, void *work_space,
    size_t reserve_space_size, void *reserve_space) {
  cudnnStatus_t status = CUDNN_STATUS_BAD_PARAM;
  struct rnn_descriptor_info rnn;
  struct rnn_data_info x_info;
  struct rnn_data_info y_info;
  struct rnn_state_info h_state;
  struct rnn_tanh_module_cache *cache = NULL;
  size_t required_weight_size = 0;
  size_t required_workspace_size = 0;
  size_t required_reserve_size = 0;
  uint64_t input_elements = 0;
  uint64_t output_elements = 0;
  uint64_t state_elements = 0;
  size_t input_bytes = 0;
  size_t output_bytes = 0;
  size_t lengths_bytes = 0;
  cudaStream_t stream = NULL;
  bool x_ready = false;
  bool y_ready = false;
  memset(&x_info, 0, sizeof(x_info));
  memset(&y_info, 0, sizeof(y_info));

  if (c_desc || cx_pointer || dcy_pointer || dcx_pointer)
    return CUDNN_STATUS_NOT_SUPPORTED;
  status = rnn_get_stream(handle, &stream);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_validate_configuration(rnn_desc, &rnn);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (rnn.cell_mode != CUDNN_RNN_TANH) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }
  status = rnn_data_descriptor_info(x_desc, true, &x_info);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  x_ready = true;
  status = rnn_data_descriptor_info(y_desc, true, &y_info);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  y_ready = true;
  if (x_info.data_type != CUDNN_DATA_FLOAT ||
      y_info.data_type != CUDNN_DATA_FLOAT ||
      x_info.layout != CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED ||
      y_info.layout != x_info.layout ||
      x_info.max_sequence_length != y_info.max_sequence_length ||
      x_info.batch_size != y_info.batch_size ||
      x_info.vector_size != rnn.input_size ||
      y_info.vector_size != rnn.hidden_size || x_info.max_sequence_length <= 0 ||
      x_info.max_sequence_length > 65535) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }
  for (int batch = 0; batch < x_info.batch_size; ++batch) {
    if (x_info.sequence_lengths[batch] != y_info.sequence_lengths[batch]) {
      status = CUDNN_STATUS_BAD_PARAM;
      goto done;
    }
  }
  status = rnn_tensor_state_info(h_desc, x_info.batch_size, rnn.hidden_size,
                                 &h_state);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_weight_space_size(&rnn, &required_weight_size);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  nvk_cudnn_rnn_lstm_training_reserve_v1 storage;
  status = rnn_forward_storage(&rnn, &x_info, CUDNN_FWD_MODE_TRAINING,
                               &required_workspace_size, &storage);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  required_reserve_size = (size_t)storage.total_bytes;
  if (!rnn_checked_mul_u64((uint64_t)x_info.max_sequence_length,
                           (uint64_t)x_info.batch_size, &input_elements) ||
      !rnn_checked_mul_u64(input_elements, (uint64_t)rnn.input_size,
                           &input_elements) ||
      !rnn_checked_mul_u64((uint64_t)x_info.max_sequence_length,
                           (uint64_t)x_info.batch_size, &output_elements) ||
      !rnn_checked_mul_u64(output_elements, (uint64_t)rnn.hidden_size,
                           &output_elements) ||
      !rnn_checked_mul_u64((uint64_t)x_info.batch_size,
                           (uint64_t)rnn.hidden_size, &state_elements) ||
      input_elements > NVK_CUDNN_RNN_MAX_ELEMENTS ||
      output_elements > NVK_CUDNN_RNN_MAX_ELEMENTS ||
      state_elements > NVK_CUDNN_RNN_MAX_ELEMENTS ||
      input_elements > SIZE_MAX / sizeof(float) ||
      output_elements > SIZE_MAX / sizeof(float) ||
      state_elements > SIZE_MAX / sizeof(float)) {
    status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    goto done;
  }
  input_bytes = (size_t)input_elements * sizeof(float);
  output_bytes = (size_t)output_elements * sizeof(float);
  lengths_bytes = (size_t)x_info.batch_size * sizeof(int32_t);
  if (weight_space_size < required_weight_size ||
      work_space_size < required_workspace_size ||
      reserve_space_size < required_reserve_size) {
    status = CUDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT;
    goto done;
  }
  if (!y_pointer || !dx_pointer || !weight_space || !work_space ||
      !reserve_space) {
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    goto done;
  }
  if ((uintptr_t)reserve_space %
      _Alignof(nvk_cudnn_rnn_tanh_training_reserve_v1)) {
    status = CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER;
    goto done;
  }
  status = rnn_validate_device_pointer(y_pointer, output_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (dy_pointer) {
    status = rnn_validate_device_pointer(dy_pointer, output_bytes);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  status = rnn_validate_device_pointer(dx_pointer, input_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_validate_device_pointer(weight_space, required_weight_size);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_validate_device_pointer(work_space, required_workspace_size);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_validate_device_pointer(reserve_space, required_reserve_size);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (hx_pointer) {
    status = rnn_validate_device_pointer(hx_pointer, h_state.span_bytes);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  if (dhy_pointer) {
    status = rnn_validate_device_pointer(dhy_pointer, h_state.span_bytes);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  if (dhx_pointer) {
    status = rnn_validate_device_pointer(dhx_pointer, h_state.span_bytes);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  if (device_sequence_lengths) {
    if ((uintptr_t)device_sequence_lengths % _Alignof(int32_t)) {
      status = CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER;
      goto done;
    }
    status = nvk_cudnn_pooling_internal_validate_device_span(
        device_sequence_lengths, lengths_bytes);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  if (rnn_ranges_overlap(reserve_space, required_reserve_size, dx_pointer,
                         input_bytes) ||
      rnn_ranges_overlap(reserve_space, required_reserve_size, dy_pointer,
                         output_bytes) ||
      rnn_ranges_overlap(reserve_space, required_reserve_size, weight_space,
                         required_weight_size) ||
      rnn_ranges_overlap(reserve_space, required_reserve_size, work_space,
                         required_workspace_size) ||
      rnn_ranges_overlap(reserve_space, required_reserve_size, dhy_pointer,
                         h_state.span_bytes) ||
      rnn_ranges_overlap(reserve_space, required_reserve_size, dhx_pointer,
                         h_state.span_bytes) ||
      rnn_ranges_overlap(device_sequence_lengths, lengths_bytes, reserve_space,
                         required_reserve_size)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  status = rnn_tanh_ensure_kernels(&cache);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_tanh_ensure_training_kernels(cache);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;

  for (uint32_t reverse = (uint32_t)x_info.max_sequence_length; reverse > 0;
       --reverse) {
    const uint32_t time = reverse - 1u;
    const nvk_cudnn_rnn_tanh_backward_delta_f32_params delta = {
        .dy = (uint64_t)(uintptr_t)dy_pointer,
        .weight_space = (uint64_t)(uintptr_t)weight_space,
        .reserve_space = (uint64_t)(uintptr_t)reserve_space,
        .dhy = (uint64_t)(uintptr_t)dhy_pointer,
        .dhx = (uint64_t)(uintptr_t)dhx_pointer,
        .time = time,
        .max_sequence_length = (uint32_t)x_info.max_sequence_length,
        .batch_size = (uint32_t)x_info.batch_size,
        .input_size = (uint32_t)rnn.input_size,
        .hidden_size = (uint32_t)rnn.hidden_size,
        .dhy_batch_stride = h_state.batch_stride,
        .dhy_hidden_stride = h_state.hidden_stride,
        .dhx_batch_stride = h_state.batch_stride,
        .dhx_hidden_stride = h_state.hidden_stride};
    status = rnn_tanh_launch(cache, cache->backward_delta, &delta,
                             state_elements, (CUstream)stream);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
    const nvk_cudnn_rnn_tanh_backward_dx_f32_params dx = {
        .dx = (uint64_t)(uintptr_t)dx_pointer,
        .weight_space = (uint64_t)(uintptr_t)weight_space,
        .reserve_space = (uint64_t)(uintptr_t)reserve_space,
        .time = time,
        .max_sequence_length = (uint32_t)x_info.max_sequence_length,
        .batch_size = (uint32_t)x_info.batch_size,
        .input_size = (uint32_t)rnn.input_size,
        .hidden_size = (uint32_t)rnn.hidden_size};
    status = rnn_tanh_launch(
        cache, cache->backward_dx, &dx,
        (uint64_t)x_info.batch_size * (uint64_t)rnn.input_size,
        (CUstream)stream);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  if (dhx_pointer) {
    const nvk_cudnn_rnn_tanh_backward_dhx_f32_params dhx = {
        .weight_space = (uint64_t)(uintptr_t)weight_space,
        .reserve_space = (uint64_t)(uintptr_t)reserve_space,
        .dhy = (uint64_t)(uintptr_t)dhy_pointer,
        .dhx = (uint64_t)(uintptr_t)dhx_pointer,
        .batch_size = (uint32_t)x_info.batch_size,
        .input_size = (uint32_t)rnn.input_size,
        .hidden_size = (uint32_t)rnn.hidden_size,
        .dhy_batch_stride = h_state.batch_stride,
        .dhy_hidden_stride = h_state.hidden_stride,
        .dhx_batch_stride = h_state.batch_stride,
        .dhx_hidden_stride = h_state.hidden_stride};
    status = rnn_tanh_launch(cache, cache->backward_dhx, &dhx,
                             state_elements, (CUstream)stream);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  status = CUDNN_STATUS_SUCCESS;
done:
  if (x_ready)
    rnn_free_data_info(&x_info);
  if (y_ready)
    rnn_free_data_info(&y_info);
  return status;
}

cudnnStatus_t nvk_cudnn_rnn_tanh_backward_weights_v8(
    cudnnHandle_t handle, cudnnRNNDescriptor_t rnn_desc,
    cudnnWgradMode_t add_grad, const int32_t device_sequence_lengths[],
    cudnnRNNDataDescriptor_t x_desc, const void *x_pointer,
    cudnnTensorDescriptor_t h_desc, const void *hx_pointer,
    cudnnRNNDataDescriptor_t y_desc, const void *y_pointer,
    size_t weight_space_size, void *dweight_space,
    size_t work_space_size, void *work_space, size_t reserve_space_size,
    void *reserve_space) {
  cudnnStatus_t status = CUDNN_STATUS_BAD_PARAM;
  struct rnn_descriptor_info rnn;
  struct rnn_data_info x_info;
  struct rnn_data_info y_info;
  struct rnn_state_info h_state;
  struct rnn_tanh_module_cache *cache = NULL;
  size_t required_weight_size = 0;
  size_t required_workspace_size = 0;
  size_t required_reserve_size = 0;
  uint64_t input_elements = 0;
  uint64_t output_elements = 0;
  uint64_t state_elements = 0;
  size_t input_bytes = 0;
  size_t output_bytes = 0;
  size_t lengths_bytes = 0;
  cudaStream_t stream = NULL;
  bool x_ready = false;
  bool y_ready = false;
  memset(&x_info, 0, sizeof(x_info));
  memset(&y_info, 0, sizeof(y_info));

  if (add_grad != CUDNN_WGRAD_MODE_ADD && add_grad != CUDNN_WGRAD_MODE_SET)
    return CUDNN_STATUS_BAD_PARAM;
  status = rnn_get_stream(handle, &stream);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_validate_configuration(rnn_desc, &rnn);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (rnn.cell_mode != CUDNN_RNN_TANH) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }
  status = rnn_data_descriptor_info(x_desc, true, &x_info);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  x_ready = true;
  status = rnn_data_descriptor_info(y_desc, true, &y_info);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  y_ready = true;
  if (x_info.data_type != CUDNN_DATA_FLOAT ||
      y_info.data_type != CUDNN_DATA_FLOAT ||
      x_info.layout != CUDNN_RNN_DATA_LAYOUT_SEQ_MAJOR_UNPACKED ||
      y_info.layout != x_info.layout ||
      x_info.max_sequence_length != y_info.max_sequence_length ||
      x_info.batch_size != y_info.batch_size ||
      x_info.vector_size != rnn.input_size ||
      y_info.vector_size != rnn.hidden_size || x_info.max_sequence_length <= 0 ||
      x_info.max_sequence_length > 65535) {
    status = CUDNN_STATUS_NOT_SUPPORTED;
    goto done;
  }
  for (int batch = 0; batch < x_info.batch_size; ++batch) {
    if (x_info.sequence_lengths[batch] != y_info.sequence_lengths[batch]) {
      status = CUDNN_STATUS_BAD_PARAM;
      goto done;
    }
  }
  status = rnn_tensor_state_info(h_desc, x_info.batch_size, rnn.hidden_size,
                                 &h_state);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_weight_space_size(&rnn, &required_weight_size);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  nvk_cudnn_rnn_lstm_training_reserve_v1 storage;
  status = rnn_forward_storage(&rnn, &x_info, CUDNN_FWD_MODE_TRAINING,
                               &required_workspace_size, &storage);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  required_reserve_size = (size_t)storage.total_bytes;
  if (!rnn_checked_mul_u64((uint64_t)x_info.max_sequence_length,
                           (uint64_t)x_info.batch_size, &input_elements) ||
      !rnn_checked_mul_u64(input_elements, (uint64_t)rnn.input_size,
                           &input_elements) ||
      !rnn_checked_mul_u64((uint64_t)x_info.max_sequence_length,
                           (uint64_t)x_info.batch_size, &output_elements) ||
      !rnn_checked_mul_u64(output_elements, (uint64_t)rnn.hidden_size,
                           &output_elements) ||
      !rnn_checked_mul_u64((uint64_t)x_info.batch_size,
                           (uint64_t)rnn.hidden_size, &state_elements) ||
      input_elements > NVK_CUDNN_RNN_MAX_ELEMENTS ||
      output_elements > NVK_CUDNN_RNN_MAX_ELEMENTS ||
      state_elements > NVK_CUDNN_RNN_MAX_ELEMENTS ||
      input_elements > SIZE_MAX / sizeof(float) ||
      output_elements > SIZE_MAX / sizeof(float) ||
      state_elements > SIZE_MAX / sizeof(float)) {
    status = CUDNN_STATUS_NOT_SUPPORTED_SHAPE;
    goto done;
  }
  input_bytes = (size_t)input_elements * sizeof(float);
  output_bytes = (size_t)output_elements * sizeof(float);
  lengths_bytes = (size_t)x_info.batch_size * sizeof(int32_t);
  if (weight_space_size < required_weight_size ||
      work_space_size < required_workspace_size ||
      reserve_space_size < required_reserve_size) {
    status = CUDNN_STATUS_BAD_PARAM_SIZE_INSUFFICIENT;
    goto done;
  }
  if (!x_pointer || !y_pointer || !dweight_space || !work_space ||
      !reserve_space) {
    status = CUDNN_STATUS_BAD_PARAM_NULL_POINTER;
    goto done;
  }
  if ((uintptr_t)reserve_space %
      _Alignof(nvk_cudnn_rnn_tanh_training_reserve_v1)) {
    status = CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER;
    goto done;
  }
  status = rnn_validate_device_pointer(x_pointer, input_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_validate_device_pointer(y_pointer, output_bytes);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_validate_device_pointer(dweight_space, required_weight_size);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_validate_device_pointer(work_space, required_workspace_size);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_validate_device_pointer(reserve_space, required_reserve_size);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  if (hx_pointer) {
    status = rnn_validate_device_pointer(hx_pointer, h_state.span_bytes);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  if (device_sequence_lengths) {
    if ((uintptr_t)device_sequence_lengths % _Alignof(int32_t)) {
      status = CUDNN_STATUS_BAD_PARAM_MISALIGNED_POINTER;
      goto done;
    }
    status = nvk_cudnn_pooling_internal_validate_device_span(
        device_sequence_lengths, lengths_bytes);
    if (status != CUDNN_STATUS_SUCCESS)
      goto done;
  }
  if (rnn_ranges_overlap(reserve_space, required_reserve_size, x_pointer,
                         input_bytes) ||
      rnn_ranges_overlap(reserve_space, required_reserve_size, y_pointer,
                         output_bytes) ||
      rnn_ranges_overlap(reserve_space, required_reserve_size, dweight_space,
                         required_weight_size) ||
      rnn_ranges_overlap(reserve_space, required_reserve_size, work_space,
                         required_workspace_size) ||
      rnn_ranges_overlap(reserve_space, required_reserve_size, hx_pointer,
                         h_state.span_bytes) ||
      rnn_ranges_overlap(device_sequence_lengths, lengths_bytes, reserve_space,
                         required_reserve_size)) {
    status = CUDNN_STATUS_BAD_PARAM;
    goto done;
  }
  status = rnn_tanh_ensure_kernels(&cache);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  status = rnn_tanh_ensure_training_kernels(cache);
  if (status != CUDNN_STATUS_SUCCESS)
    goto done;
  const uint64_t weight_count =
      (uint64_t)rnn.hidden_size * (uint64_t)rnn.input_size +
      (uint64_t)rnn.hidden_size * (uint64_t)rnn.hidden_size +
      2u * (uint64_t)rnn.hidden_size;
  const nvk_cudnn_rnn_tanh_backward_weights_f32_params params = {
      .x = (uint64_t)(uintptr_t)x_pointer,
      .hx = (uint64_t)(uintptr_t)hx_pointer,
      .reserve_space = (uint64_t)(uintptr_t)reserve_space,
      .dweight_space = (uint64_t)(uintptr_t)dweight_space,
      .max_sequence_length = (uint32_t)x_info.max_sequence_length,
      .batch_size = (uint32_t)x_info.batch_size,
      .input_size = (uint32_t)rnn.input_size,
      .hidden_size = (uint32_t)rnn.hidden_size,
      .hx_batch_stride = h_state.batch_stride,
      .hx_hidden_stride = h_state.hidden_stride,
      .add_grad = add_grad == CUDNN_WGRAD_MODE_ADD};
  status = rnn_tanh_launch(cache, cache->backward_weights, &params,
                           weight_count, (CUstream)stream);
done:
  if (x_ready)
    rnn_free_data_info(&x_info);
  if (y_ready)
    rnn_free_data_info(&y_info);
  return status;
}
